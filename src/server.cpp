#include <cstdlib>
#include "ryzenai/server.h"
#include "ryzenai/tool_calls.h"
#include "ryzenai/reasoning.h"
#include <iostream>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <thread>
#include <fstream>

namespace ryzenai {

// Non-default experimental kernels require an explicit process opt-in.
static bool parseHcVariant(const ryzenai::json& j, int& v, std::string& error, const char* key = "hc_variant") {
    v=1024;
    if (!j.contains(key)) return true;
    if (!j[key].is_string()) { error="hc_variant must be a string"; return false; }
    const auto name=j[key].get<std::string>();
    if (name=="HC_AUTO") v=0;
    else if (name=="HC2048_SPLIT") v=2048;
    else if (name=="HC4096_SPLIT") v=4096;
    else if (name=="HC_FUSED") v=4097;
    else if (name=="HC_VECTOR") v=4098;
    else {
        bool found=false;
        for(int n=32;n<=1024;n+=32) if(name=="HC"+std::to_string(n)){v=n;found=true;break;}
        if(!found){error="Unknown hc_variant";return false;}
    }
    const char* enabled=std::getenv("HIPDNN_EP_HC_EXPERIMENTAL");
    if(v!=1024 && v!=0 && (!enabled || std::string(enabled)!="1")){
        error="Experimental HC variant disabled";return false;
    }
    return true;
}

static bool parseHcSelection(const json& j, GenerationParams& p, std::string& error) {
    p.hc_phased = j.contains("hc_prefill") || j.contains("hc_decode");
    p.hc_explicit = p.hc_phased || j.contains("hc_variant");
    if (!parseHcVariant(j,p.hc_variant,error)) return false;
    p.hc_prefill = p.hc_decode = p.hc_variant;
    if (!p.hc_phased) return true;
    if (j.contains("hc_variant")) { error="Use hc_variant or phase parameters, not both"; return false; }
    if (!parseHcVariant(j,p.hc_prefill,error,"hc_prefill") ||
        !parseHcVariant(j,p.hc_decode,error,"hc_decode")) return false;
    if (p.hc_prefill==0) p.hc_prefill=1024;
    if (p.hc_decode==0) p.hc_decode=736;
    const char* enabled=std::getenv("HIPDNN_EP_HC_EXPERIMENTAL");
    if (p.hc_decode!=1024 && (!enabled || std::string(enabled)!="1")) {
        error="Experimental decode variant disabled"; return false;
    }
    return true;
}
static void copyHcSelection(GenerationParams& p,const GenerationParams& hc) {
    p.hc_variant=hc.hc_variant; p.hc_explicit=hc.hc_explicit;
    p.hc_phased=hc.hc_phased; p.hc_prefill=hc.hc_prefill; p.hc_decode=hc.hc_decode;
}
static void addHcDispatch(json& response,const CompletionTimingData& t) {
    if (t.hc_variant>=0)
        response["hc_dispatch"]={{"variant_id",t.hc_variant},{"hits",t.hc_hits},{"fallbacks",t.hc_fallbacks}};
    if (t.hc_prefill>=0) {
        response["hc_dispatch"]={{"prefill",{{"variant_id",t.hc_prefill},{"hits",t.hc_prefill_hits},{"fallbacks",t.hc_prefill_fallbacks}}},
                                 {"decode",{{"variant_id",t.hc_decode},{"hits",t.hc_decode_hits},{"fallbacks",t.hc_decode_fallbacks}}}};
    }
}


namespace {

// Minimal base64 decoder for image data URLs.
std::string base64_decode(const std::string& input) {
    static const std::string chars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::vector<int> T(256, -1);
    for (int i = 0; i < 64; i++) T[static_cast<unsigned char>(chars[i])] = i;
    int val = 0, valb = -8;
    for (unsigned char c : input) {
        if (T[c] == -1) continue;  // skip whitespace/newlines/padding
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// Resolve a single image reference (data URL, local file path) to raw bytes.
// Returns empty string if it cannot be resolved.
std::string resolve_image_bytes(const std::string& url) {
    const std::string data_prefix = "data:";
    if (url.rfind(data_prefix, 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) return "";
        bool is_b64 = url.substr(0, comma).find(";base64") != std::string::npos;
        std::string payload = url.substr(comma + 1);
        return is_b64 ? base64_decode(payload) : payload;
    }
    // Local file path fallback (file:// or bare path)
    std::string path = url;
    const std::string file_prefix = "file:///";
    if (path.rfind("file:///", 0) == 0) path = path.substr(file_prefix.size());
    else if (path.rfind("file://", 0) == 0) path = path.substr(std::string("file://").size());
    std::ifstream f(path, std::ios::binary);
    if (f.good()) {
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }
    return "";
}

// Extract image bytes from OpenAI-style messages with array content
// (items of {"type":"image_url","image_url":{"url":...}} or {"image_url":...}).
std::vector<std::string> extract_request_images(const json& request_json) {
    std::vector<std::string> images;
    if (!request_json.contains("messages") || !request_json["messages"].is_array()) {
        return images;
    }
    for (const auto& msg : request_json["messages"]) {
        if (!msg.contains("content") || !msg["content"].is_array()) continue;
        for (const auto& item : msg["content"]) {
            if (!item.is_object()) continue;
            std::string url;
            if (item.contains("image_url")) {
                const auto& iu = item["image_url"];
                if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
                    url = iu["url"].get<std::string>();
                } else if (iu.is_string()) {
                    url = iu.get<std::string>();
                }
            } else if (item.value("type", "") == "image" && item.contains("url") && item["url"].is_string()) {
                url = item["url"].get<std::string>();
            }
            if (url.empty()) continue;
            std::string bytes = resolve_image_bytes(url);
            if (!bytes.empty()) {
                images.push_back(std::move(bytes));
            } else {
                std::cerr << "[WARNING] Could not resolve image reference (skipped)" << std::endl;
            }
        }
    }
    return images;
}

}  // namespace

RyzenAIServer::RyzenAIServer(const CommandLineArgs& args) 
    : args_(args) {
    
    std::cout << "\n";
    std::cout << "===============================================================\n";
    std::cout << "            Ryzen AI LLM Server                                \n";
    std::cout << "            OpenAI API Compatible                              \n";
    std::cout << "===============================================================\n";
    std::cout << "\n";
    
    // Load the model
    loadModel();
    
    // Create HTTP server
    http_server_ = std::make_unique<httplib::Server>();
    
    // Enable multi-threading for better request handling performance
    http_server_->new_task_queue = [] { 
        std::cout << "[Server] Creating thread pool with 8 threads" << std::endl;
        return new httplib::ThreadPool(8);
    };
    
    std::cout << "[Server] HTTP server initialized with thread pool (8 threads)" << std::endl;
    
    // Setup routes
    setupRoutes();
    
    std::cout << "[Server] Initialization complete\n" << std::endl;
}

RyzenAIServer::~RyzenAIServer() {
    stop();
}

GenerationParams RyzenAIServer::createGenerationParams(int max_tokens, float temperature, float top_p, 
                                                       int top_k, float repeat_penalty, 
                                                       const std::vector<std::string>& stop) const {
    // Start with defaults from genai_config.json (or hardcoded defaults if no config)
    GenerationParams params = inference_engine_->getDefaultParams();
    
    std::cout << "[createGenerationParams] Input max_tokens=" << max_tokens << std::endl;
    std::cout << "[createGenerationParams] Default params.max_length=" << params.max_length << std::endl;
    
    // Always apply user-provided values, regardless of whether they match defaults
    // The request parsing already handles providing defaults when values aren't specified
    params.max_length = max_tokens;
    params.temperature = temperature;
    params.top_p = top_p;
    params.top_k = top_k;
    params.repetition_penalty = repeat_penalty;
    params.stop_sequences = stop;
    
    std::cout << "[createGenerationParams] Final params: max_length=" << params.max_length
              << ", temperature=" << params.temperature 
              << ", top_p=" << params.top_p 
              << ", top_k=" << params.top_k 
              << ", do_sample=" << params.do_sample
              << ", repetition_penalty=" << params.repetition_penalty << std::endl;
    
    return params;
}

void RyzenAIServer::loadModel() {
    std::cout << "[Server] Loading model..." << std::endl;
    std::cout << "[Server] Model path: " << args_.model_path << std::endl;
    
    try {
        inference_engine_ = std::make_unique<InferenceEngine>(
            args_.model_path,
            args_.ctx_size
        );
        
        model_id_ = extractModelName(args_.model_path);
        
        std::cout << "[Server] [OK] Model loaded: " << model_id_ << std::endl;
        std::cout << "[Server] [OK] Execution mode: " << inference_engine_->getExecutionMode() << std::endl;
        std::cout << "[Server] [OK] Max prompt length: " << inference_engine_->getMaxPromptLength() << " tokens" << std::endl;
        std::cout << "[Server] [OK] Ryzen AI version: " << inference_engine_->getRyzenAIVersion() << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] Failed to load model: " << e.what() << std::endl;
        throw;
    }
}

std::string RyzenAIServer::extractModelName(const std::string& model_path) {
    // Extract the last component of the path
    size_t last_slash = model_path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        return model_path.substr(last_slash + 1);
    }
    return model_path;
}

void RyzenAIServer::setupRoutes() {
    std::cout << "[Server] Setting up routes..." << std::endl;
    
    // Set CORS headers for all responses
    http_server_->set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization"}
    });
    
    // Handle OPTIONS requests (CORS preflight)
    http_server_->Options(".*", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });
    
    // Health endpoint
    http_server_->Get("/health", [this](const httplib::Request& req, httplib::Response& res) {
        handleHealth(req, res);
    });
    
    // Completions endpoint
    http_server_->Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
        handleCompletions(req, res);
    });
    
    // Chat completions endpoint
    http_server_->Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        handleChatCompletions(req, res);
    });
    
    // Responses endpoint
    http_server_->Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        handleResponses(req, res);
    });

    // Chat session reset endpoint: drops the multi-turn KV cache so the next
    // conversation starts fresh (Lemonade forwards /api/v1/chat/sessions/reset here).
    http_server_->Post("/v1/sessions/reset", [this](const httplib::Request& req, httplib::Response& res) {
        handleSessionReset(req, res);
    });

    // Root redirect
    http_server_->Get("/", [this](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"message", "Ryzen AI LLM Server"},
            {"version", RYZENAI_SERVER_VERSION},
            {"model", model_id_},
            {"endpoints", {
                "/health",
                "/v1/completions",
                "/v1/chat/completions",
                "/v1/responses"
            }}
        };
        res.set_content(response.dump(2), "application/json");
    });
    
    std::cout << "[Server] [OK] Routes configured" << std::endl;
}

json RyzenAIServer::createErrorResponse(const std::string& message, const std::string& type) {
    return {
        {"error", {
            {"message", message},
            {"type", type}
        }}
    };
}

void RyzenAIServer::handleHealth(const httplib::Request& req, httplib::Response& res) {
    json response = {
        {"status", "ok"},
        {"model", model_id_},
        {"execution_mode", inference_engine_->getExecutionMode()},
        {"model_path", args_.model_path},
        {"max_prompt_length", inference_engine_->getMaxPromptLength()},
        {"ryzenai_version", inference_engine_->getRyzenAIVersion()}
    };

    res.set_content(response.dump(2), "application/json");
}

void RyzenAIServer::handleSessionReset(const httplib::Request& req, httplib::Response& res) {
    (void)req;
    try {
        inference_engine_->resetChatSession();
        json response = {{"status", "success"}, {"message", "chat session reset"}};
        res.set_content(response.dump(), "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        res.set_content(createErrorResponse(e.what(), "internal_error").dump(), "application/json");
    }
}

void RyzenAIServer::handleCompletions(const httplib::Request& req, httplib::Response& res) {
    try {
        // Parse request
        json request_json = json::parse(req.body);
        GenerationParams hc_selection; std::string hc_error;
        if (!parseHcSelection(request_json,hc_selection,hc_error)) {
            res.status=400;
            res.set_content(createErrorResponse(hc_error,"invalid_request").dump(),"application/json");
            return;
        }
        auto comp_req = CompletionRequest::fromJSON(request_json);
        
        if (comp_req.prompt.empty()) {
            res.status = 400;
            res.set_content(createErrorResponse("Missing prompt", "invalid_request").dump(), 
                          "application/json");
            return;
        }
        
        std::cout << "[Server] Completion request (stream=" << comp_req.stream 
                  << ", echo=" << comp_req.echo
                  << ", temperature=" << comp_req.temperature 
                  << ", top_p=" << comp_req.top_p 
                  << ", top_k=" << comp_req.top_k << ")" << std::endl;
        
        if (comp_req.stream) {
            if (comp_req.echo) {
                std::cout << "[Server] Warning: `echo` parameter is not supported for streaming completions" << std::endl;
            }
            // REAL-TIME STREAMING: Send chunks as tokens are generated
            res.set_header("Content-Type", "text/event-stream");
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");
            
            GenerationParams params = createGenerationParams(
                comp_req.max_tokens, comp_req.temperature, comp_req.top_p,
                comp_req.top_k, comp_req.repeat_penalty, comp_req.stop
            );
            copyHcSelection(params,hc_selection);
            
            std::string prompt = comp_req.prompt;
            std::string model_id = model_id_;
            
            // Count prompt tokens before streaming
            int prompt_tokens = inference_engine_->countTokens(prompt);
            
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, prompt, params, model_id, prompt_tokens](size_t offset, httplib::DataSink& sink) {
                    if (offset > 0) return false; // Only run once
                    
                    try {
                        // Track timing for telemetry
                        auto start_time = std::chrono::high_resolution_clock::now();
                        auto first_token_time = start_time;
                        bool first_token_received = false;
                        int token_count = 0;
                        
                        // Create reasoning parser for streaming
                        ReasoningStreamParser reasoning_parser;
                        
                        // Generate and send tokens in real-time
                        inference_engine_->streamComplete(prompt, params, 
                            [&sink, model_id, &token_count, &reasoning_parser, &first_token_received, &first_token_time](const std::string& token, bool is_final) -> bool {
                                // Track time to first token
                                if (!first_token_received && !token.empty()) {
                                    first_token_time = std::chrono::high_resolution_clock::now();
                                    first_token_received = true;
                                }
                                
                                // Process token through reasoning parser
                                auto [reasoning_part, content_part] = reasoning_parser.processToken(token);
                                
                                // Helper function to escape JSON strings
                                auto escapeJson = [](const std::string& str) -> std::string {
                                    std::string escaped = str;
                                    size_t pos = 0;
                                    while ((pos = escaped.find('\\', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\\\");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped.find('"', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\\"");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped.find('\n', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\n");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped.find('\r', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\r");
                                        pos += 2;
                                    }
                                    return escaped;
                                };
                                
                                // Send reasoning content chunk if present
                                if (!reasoning_part.empty()) {
                                    std::string escaped_reasoning = escapeJson(reasoning_part);
                                    std::string reasoning_chunk_json = 
                                        "{\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                                        "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                        ",\"model\":\"" + model_id + 
                                        "\",\"choices\":[{\"index\":0,\"reasoning_content\":\"" + escaped_reasoning + 
                                        "\",\"finish_reason\":null}]}";
                                    
                                    std::string reasoning_chunk_str = "data: " + reasoning_chunk_json + "\n\n";
                                    if (!sink.write(reasoning_chunk_str.c_str(), reasoning_chunk_str.size())) {
                                        return false; // Client disconnected, stop generation
                                    }
                                }
                                
                                // Send regular content chunk if present
                                if (!content_part.empty()) {
                                    std::string escaped_content = escapeJson(content_part);
                                    std::string finish_reason = is_final ? "\"stop\"" : "null";
                                    std::string chunk_json = 
                                        "{\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                                        "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                        ",\"model\":\"" + model_id + 
                                        "\",\"choices\":[{\"index\":0,\"text\":\"" + escaped_content + 
                                        "\",\"finish_reason\":" + finish_reason + "}]}";
                                    
                                    std::string chunk_str = "data: " + chunk_json + "\n\n";
                                    if (!sink.write(chunk_str.c_str(), chunk_str.size())) {
                                        return false; // Client disconnected, stop generation
                                    }
                                }
                                
                                // If this is the final token, flush any remaining buffered content
                                if (is_final) {
                                    auto [final_reasoning, final_content] = reasoning_parser.flush();
                                    
                                    // Send any remaining reasoning content
                                    if (!final_reasoning.empty()) {
                                        std::string escaped_reasoning = escapeJson(final_reasoning);
                                        std::string reasoning_chunk_json = 
                                            "{\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                                            "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                            ",\"model\":\"" + model_id + 
                                            "\",\"choices\":[{\"index\":0,\"reasoning_content\":\"" + escaped_reasoning + 
                                            "\",\"finish_reason\":null}]}";
                                        
                                        std::string reasoning_chunk_str = "data: " + reasoning_chunk_json + "\n\n";
                                        if (!sink.write(reasoning_chunk_str.c_str(), reasoning_chunk_str.size())) {
                                            return false;
                                        }
                                    }
                                    
                                    // Send any remaining regular content
                                    if (!final_content.empty()) {
                                        std::string escaped_content = escapeJson(final_content);
                                        std::string chunk_json = 
                                            "{\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                                            "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                            ",\"model\":\"" + model_id + 
                                            "\",\"choices\":[{\"index\":0,\"text\":\"" + escaped_content + 
                                            "\",\"finish_reason\":\"stop\"}]}";
                                        
                                        std::string chunk_str = "data: " + chunk_json + "\n\n";
                                        if (!sink.write(chunk_str.c_str(), chunk_str.size())) {
                                            return false;
                                        }
                                    }
                                }
                                
                                token_count++;
                                return true; // Continue generation
                            }
                        );
                        
                        // After generation completes, do a final flush to catch any remaining buffered content
                        auto [final_reasoning, final_content] = reasoning_parser.flush();
                        
                        // Helper function to escape JSON strings
                        auto escapeJson = [](const std::string& str) -> std::string {
                            std::string escaped = str;
                            size_t pos = 0;
                            while ((pos = escaped.find('\\', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\\\");
                                pos += 2;
                            }
                            pos = 0;
                            while ((pos = escaped.find('"', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\\"");
                                pos += 2;
                            }
                            pos = 0;
                            while ((pos = escaped.find('\n', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\n");
                                pos += 2;
                            }
                            pos = 0;
                            while ((pos = escaped.find('\r', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\r");
                                pos += 2;
                            }
                            return escaped;
                        };
                        
                        // Send any remaining reasoning content
                        if (!final_reasoning.empty()) {
                            std::string escaped_reasoning = escapeJson(final_reasoning);
                            std::string reasoning_chunk_json = 
                                "{\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                                "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                ",\"model\":\"" + model_id + 
                                "\",\"choices\":[{\"index\":0,\"reasoning_content\":\"" + escaped_reasoning + 
                                "\",\"finish_reason\":null}]}";
                            
                            std::string reasoning_chunk_str = "data: " + reasoning_chunk_json + "\n\n";
                            sink.write(reasoning_chunk_str.c_str(), reasoning_chunk_str.size());
                        }
                        
                        // Send any remaining regular content
                        if (!final_content.empty()) {
                            std::string escaped_content = escapeJson(final_content);
                            std::string chunk_json = 
                                "{\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                                "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                ",\"model\":\"" + model_id + 
                                "\",\"choices\":[{\"index\":0,\"text\":\"" + escaped_content + 
                                "\",\"finish_reason\":\"stop\"}]}";
                            
                            std::string chunk_str = "data: " + chunk_json + "\n\n";
                            sink.write(chunk_str.c_str(), chunk_str.size());
                        }
                        
                        // Calculate timing metrics
                        auto end_time = std::chrono::high_resolution_clock::now();
                        auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
                        auto ttft_duration = std::chrono::duration_cast<std::chrono::milliseconds>(first_token_time - start_time);
                        double ttft_seconds = ttft_duration.count() / 1000.0;
                        double total_seconds = total_duration.count() / 1000.0;
                        double tokens_per_second = (token_count > 0 && total_seconds > 0) ? (token_count / total_seconds) : 0.0;
                        
                        // Send final chunk with usage data (for telemetry parsing)
                        std::string usage_chunk = 
                            "data: {\"id\":\"cmpl-" + std::to_string(std::time(nullptr)) + 
                            "\",\"object\":\"text_completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                            ",\"model\":\"" + model_id + 
                            "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":null}]," +
                            "\"usage\":{" +
                                "\"prompt_tokens\":" + std::to_string(prompt_tokens) + "," +
                                "\"completion_tokens\":" + std::to_string(token_count) + "," +
                                "\"total_tokens\":" + std::to_string(prompt_tokens + token_count) + "," +
                                "\"prefill_duration_ttft\":" + std::to_string(ttft_seconds) + "," +
                                "\"decoding_speed_tps\":" + std::to_string(tokens_per_second) +
                            "}}\n\n";
                        sink.write(usage_chunk.c_str(), usage_chunk.size());
                        
                        // Send [DONE] marker
                        const char* done_msg = "data: [DONE]\n\n";
                        sink.write(done_msg, strlen(done_msg));
                        sink.done();
                        
                        std::cout << "[Server] [OK] Streamed " << token_count << " tokens" << std::endl;
                        
                    } catch (const std::exception& e) {
                        std::cerr << "[ERROR] Streaming failed: " << e.what() << std::endl;
                        json error_chunk = createErrorResponse(e.what(), "inference_error");
                        std::string error_str = "data: " + error_chunk.dump() + "\n\n";
                        sink.write(error_str.c_str(), error_str.size());
                        sink.done();
                    }
                    
                    return false;
                }
            );
            
        } else {
            // Non-streaming response
            GenerationParams params = createGenerationParams(
                comp_req.max_tokens, comp_req.temperature, comp_req.top_p,
                comp_req.top_k, comp_req.repeat_penalty, comp_req.stop
            );
            copyHcSelection(params,hc_selection);
            
            CompletionTimingData timing;
            std::string output = inference_engine_->complete(comp_req.prompt, params, &timing);
            
            // Parse reasoning content from output
            auto reasoning_result = parseReasoningContent(output);
            std::string content = reasoning_result.regular_content;
            std::string reasoning_content = reasoning_result.reasoning_content;
            
            if (reasoning_result.has_reasoning) {
                std::cout << "[Server] Extracted reasoning content (" << reasoning_content.length() << " chars)" << std::endl;
            }
            
            // If echo=True, prepend the prompt to the output (matching Python reference)
            std::string final_text = comp_req.echo ? (comp_req.prompt + content) : content;
            
            // Count prompt tokens; completion_tokens from timing data
            int prompt_tokens = inference_engine_->countTokens(comp_req.prompt);
            int completion_tokens = timing.token_count;
            int total_tokens = prompt_tokens + completion_tokens;
            
            // Build choice object
            json choice = {
                {"index", 0},
                {"text", final_text},
                {"finish_reason", "stop"}
            };
            
            // Add reasoning_content if present
            if (reasoning_result.has_reasoning && !reasoning_content.empty()) {
                choice["reasoning_content"] = reasoning_content;
            }
            
            json response = {
                {"id", "cmpl-" + std::to_string(std::time(nullptr))},
                {"object", "text_completion"},
                {"created", std::time(nullptr)},
                {"model", model_id_},
                {"choices", {choice}},
                {"usage", {
                    {"prompt_tokens", prompt_tokens},
                    {"completion_tokens", completion_tokens},
                    {"total_tokens", total_tokens},
                    {"completion_time_ms", timing.total_time_ms},
                    {"prefill_duration_ttft", timing.ttft_seconds},
                    {"decoding_speed_tps", timing.tps}
                }}
            };
            
            std::cout << "[Server] [OK] Completion generated (" << timing.total_time_ms << "ms)" << std::endl;
            addHcDispatch(response,timing);
            res.set_content(response.dump(), "application/json");
        }
        
    } catch (const json::exception& e) {
        res.status = 400;
        res.set_content(createErrorResponse("Invalid JSON: " + std::string(e.what()), 
                                          "parse_error").dump(), 
                       "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        res.set_content(createErrorResponse(e.what(), "internal_error").dump(), 
                       "application/json");
    }
}

void RyzenAIServer::handleChatCompletions(const httplib::Request& req, httplib::Response& res) {
    try {
        // Parse request
        json request_json = json::parse(req.body);
        GenerationParams hc_selection; std::string hc_error;
        if (!parseHcSelection(request_json,hc_selection,hc_error)) {
            res.status=400;
            res.set_content(createErrorResponse(hc_error,"invalid_request").dump(),"application/json");
            return;
        }
        auto chat_req = ChatCompletionRequest::fromJSON(request_json);
        
        if (chat_req.messages.empty()) {
            res.status = 400;
            res.set_content(createErrorResponse("Missing messages", "invalid_request").dump(),
                          "application/json");
            return;
        }

        // Multimodal branch: a VLM request carrying images is handled separately
        // (OpenAI image_url content -> OGA vision pipeline). Returns early.
        if (inference_engine_->isMultimodal()) {
            std::vector<std::string> images = extract_request_images(request_json);
            if (!images.empty()) {
                handleMultimodalChat(request_json, chat_req, images, res);
                return;
            }
        }

        // Convert messages to JSON array for chat template. Use the raw request
        // messages so structured (array) content survives for the template.
        json messages_array = request_json.contains("messages") ? request_json["messages"] : json::array();
        
        // Apply the model's chat template (with tools if provided)
        std::string tools_json = chat_req.tools.empty() ? "" : chat_req.tools.dump();
        
        std::cout << "[Server] Chat completion request (stream=" << chat_req.stream;
        if (!tools_json.empty()) {
            std::cout << ", with " << chat_req.tools.size() << " tools";
            std::cout << ")" << std::endl;
            std::cout << "[Server DEBUG] Tools JSON: " << tools_json << std::endl;
        } else {
            std::cout << ")" << std::endl;
        }
        
        std::string prompt = inference_engine_->applyChatTemplate(messages_array.dump(), tools_json);
        std::cout << "[Server DEBUG] Generated prompt length: " << prompt.length() << " chars" << std::endl;
        std::cout << "[Server DEBUG] Prompt (first 500 chars): " << prompt.substr(0, std::min(size_t(500), prompt.length())) << std::endl;
        
        if (chat_req.stream) {
            // REAL-TIME STREAMING: Send chunks as tokens are generated
            res.set_header("Content-Type", "text/event-stream");
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");
            
            GenerationParams params = createGenerationParams(
                chat_req.max_tokens, chat_req.temperature, chat_req.top_p,
                chat_req.top_k, chat_req.repeat_penalty, chat_req.stop
            );
            copyHcSelection(params,hc_selection);
            
            std::string model_id = model_id_;
            bool has_tools = !chat_req.tools.empty();
            
            // Count prompt tokens before streaming
            int prompt_tokens = inference_engine_->countTokens(prompt);
            
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, prompt, params, model_id, has_tools, prompt_tokens](size_t offset, httplib::DataSink& sink) {
                    if (offset > 0) return false; // Only run once
                    
                    try {
                        // Track timing for telemetry
                        auto start_time = std::chrono::high_resolution_clock::now();
                        auto first_token_time = start_time;
                        bool first_token_received = false;
                        int token_count = 0;
                        
                        // Accumulate full response for tool call extraction
                        std::string full_response;
                        
                        // Create reasoning parser for streaming
                        ReasoningStreamParser reasoning_parser;
                        
                        // Generate and send tokens in real-time
                        inference_engine_->streamComplete(prompt, params, 
                            [&sink, model_id, &token_count, &full_response, &reasoning_parser, &first_token_received, &first_token_time](const std::string& token, bool is_final) -> bool {
                                // Track time to first token
                                if (!first_token_received && !token.empty()) {
                                    first_token_time = std::chrono::high_resolution_clock::now();
                                    first_token_received = true;
                                }
                                
                                // Accumulate for tool call extraction
                                full_response += token;
                                
                                // Process token through reasoning parser
                                auto [reasoning_part, content_part] = reasoning_parser.processToken(token);
                                
                                // Helper function to escape JSON strings
                                auto escapeJson = [](const std::string& str) -> std::string {
                                    std::string escaped = str;
                                    size_t pos = 0;
                                    while ((pos = escaped.find('\\', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\\\");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped.find('"', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\\"");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped.find('\n', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\n");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped.find('\r', pos)) != std::string::npos) {
                                        escaped.replace(pos, 1, "\\r");
                                        pos += 2;
                                    }
                                    return escaped;
                                };
                                
                                // Send reasoning content chunk if present
                                if (!reasoning_part.empty()) {
                                    std::string escaped_reasoning = escapeJson(reasoning_part);
                                    std::string reasoning_chunk_json = 
                                        "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                        ",\"model\":\"" + model_id + 
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + escaped_reasoning + 
                                        "\"},\"finish_reason\":null}]}";
                                    
                                    std::string reasoning_chunk_str = "data: " + reasoning_chunk_json + "\n\n";
                                    if (!sink.write(reasoning_chunk_str.c_str(), reasoning_chunk_str.size())) {
                                        return false; // Client disconnected, stop generation
                                    }
                                }
                                
                                // Send regular content chunk if present
                                if (!content_part.empty()) {
                                    std::string escaped_content = escapeJson(content_part);
                                    std::string finish_reason = is_final ? "\"stop\"" : "null";
                                    std::string chunk_json = 
                                        "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                        ",\"model\":\"" + model_id + 
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + escaped_content + 
                                        "\"},\"finish_reason\":" + finish_reason + "}]}";
                                    
                                    std::string chunk_str = "data: " + chunk_json + "\n\n";
                                    if (!sink.write(chunk_str.c_str(), chunk_str.size())) {
                                        return false; // Client disconnected, stop generation
                                    }
                                }
                                
                                // If this is the final token, flush any remaining buffered content
                                if (is_final) {
                                    auto [final_reasoning, final_content] = reasoning_parser.flush();
                                    
                                    // Send any remaining reasoning content
                                    if (!final_reasoning.empty()) {
                                        std::string escaped_reasoning = escapeJson(final_reasoning);
                                        std::string reasoning_chunk_json = 
                                            "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                            ",\"model\":\"" + model_id + 
                                            "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + escaped_reasoning + 
                                            "\"},\"finish_reason\":null}]}";
                                        
                                        std::string reasoning_chunk_str = "data: " + reasoning_chunk_json + "\n\n";
                                        if (!sink.write(reasoning_chunk_str.c_str(), reasoning_chunk_str.size())) {
                                            return false;
                                        }
                                    }
                                    
                                    // Send any remaining regular content
                                    if (!final_content.empty()) {
                                        std::string escaped_content = escapeJson(final_content);
                                        std::string chunk_json = 
                                            "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                            ",\"model\":\"" + model_id + 
                                            "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + escaped_content + 
                                            "\"},\"finish_reason\":\"stop\"}]}";
                                        
                                        std::string chunk_str = "data: " + chunk_json + "\n\n";
                                        if (!sink.write(chunk_str.c_str(), chunk_str.size())) {
                                            return false;
                                        }
                                    }
                                }
                                
                                token_count++;
                                return true; // Continue generation
                            }
                        );
                        
                        // After generation completes, do a final flush to catch any remaining buffered content
                        // This handles the case where the last few tokens didn't trigger processing due to buffer size
                        auto [final_reasoning, final_content] = reasoning_parser.flush();
                        
                        // Helper function to escape JSON strings (reused from above)
                        auto escapeJson = [](const std::string& str) -> std::string {
                            std::string escaped = str;
                            size_t pos = 0;
                            while ((pos = escaped.find('\\', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\\\");
                                pos += 2;
                            }
                            pos = 0;
                            while ((pos = escaped.find('"', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\\"");
                                pos += 2;
                            }
                            pos = 0;
                            while ((pos = escaped.find('\n', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\n");
                                pos += 2;
                            }
                            pos = 0;
                            while ((pos = escaped.find('\r', pos)) != std::string::npos) {
                                escaped.replace(pos, 1, "\\r");
                                pos += 2;
                            }
                            return escaped;
                        };
                        
                        // Send any remaining reasoning content
                        if (!final_reasoning.empty()) {
                            std::string escaped_reasoning = escapeJson(final_reasoning);
                            std::string reasoning_chunk_json = 
                                "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                ",\"model\":\"" + model_id + 
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + escaped_reasoning + 
                                "\"},\"finish_reason\":null}]}";
                            
                            std::string reasoning_chunk_str = "data: " + reasoning_chunk_json + "\n\n";
                            sink.write(reasoning_chunk_str.c_str(), reasoning_chunk_str.size());
                        }
                        
                        // Send any remaining regular content
                        if (!final_content.empty()) {
                            std::string escaped_content = escapeJson(final_content);
                            std::string chunk_json = 
                                "{\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                ",\"model\":\"" + model_id + 
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + escaped_content + 
                                "\"},\"finish_reason\":\"stop\"}]}";
                            
                            std::string chunk_str = "data: " + chunk_json + "\n\n";
                            sink.write(chunk_str.c_str(), chunk_str.size());
                        }
                        
                        // Extract and send tool calls if tools were provided
                        if (has_tools) {
                            auto [extracted_tool_calls, cleaned_text] = extractToolCalls(full_response);
                            if (!extracted_tool_calls.empty()) {
                                std::cout << "[Server] Extracted " << extracted_tool_calls.size() << " tool call(s) from stream" << std::endl;
                                
                                // Send tool calls as delta chunks
                                for (const auto& tool_call : extracted_tool_calls) {
                                    // Escape arguments for JSON
                                    std::string tool_call_args = tool_call.arguments.dump();
                                    std::string escaped_args = tool_call_args;
                                    size_t pos = 0;
                                    while ((pos = escaped_args.find('\\', pos)) != std::string::npos) {
                                        escaped_args.replace(pos, 1, "\\\\");
                                        pos += 2;
                                    }
                                    pos = 0;
                                    while ((pos = escaped_args.find('"', pos)) != std::string::npos) {
                                        escaped_args.replace(pos, 1, "\\\"");
                                        pos += 2;
                                    }
                                    
                                    std::string tool_call_chunk = 
                                        "data: {\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                                        ",\"model\":\"" + model_id + 
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"-\",\"type\":\"function\",\"function\":{\"name\":\"" + tool_call.name + 
                                        "\",\"arguments\":\"" + escaped_args + "\"}}]},\"finish_reason\":null}]}\n\n";
                                    
                                    sink.write(tool_call_chunk.c_str(), tool_call_chunk.size());
                                }
                            }
                        }
                        
                        // Calculate timing metrics
                        auto end_time = std::chrono::high_resolution_clock::now();
                        auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
                        auto ttft_duration = std::chrono::duration_cast<std::chrono::milliseconds>(first_token_time - start_time);
                        double ttft_seconds = ttft_duration.count() / 1000.0;
                        double total_seconds = total_duration.count() / 1000.0;
                        double tokens_per_second = (token_count > 0 && total_seconds > 0) ? (token_count / total_seconds) : 0.0;
                        
                        // Send final chunk with usage data (for telemetry parsing)
                        std::string usage_chunk = 
                            "data: {\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) + 
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) + 
                            ",\"model\":\"" + model_id + 
                            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}]," +
                            "\"usage\":{" +
                                "\"prompt_tokens\":" + std::to_string(prompt_tokens) + "," +
                                "\"completion_tokens\":" + std::to_string(token_count) + "," +
                                "\"total_tokens\":" + std::to_string(prompt_tokens + token_count) + "," +
                                "\"prefill_duration_ttft\":" + std::to_string(ttft_seconds) + "," +
                                "\"decoding_speed_tps\":" + std::to_string(tokens_per_second) +
                            "}}\n\n";
                        sink.write(usage_chunk.c_str(), usage_chunk.size());
                        
                        // Send [DONE] marker
                        const char* done_msg = "data: [DONE]\n\n";
                        sink.write(done_msg, strlen(done_msg));
                        sink.done();
                        
                        std::cout << "[Server] [OK] Streamed " << token_count << " tokens" << std::endl;
                        
                    } catch (const std::exception& e) {
                        std::cerr << "[ERROR] Streaming failed: " << e.what() << std::endl;
                        json error_chunk = createErrorResponse(e.what(), "inference_error");
                        std::string error_str = "data: " + error_chunk.dump() + "\n\n";
                        sink.write(error_str.c_str(), error_str.size());
                        sink.done();
                    }
                    
                    return false;
                }
            );
            
        } else {
            // Non-streaming response
            GenerationParams params = createGenerationParams(
                chat_req.max_tokens, chat_req.temperature, chat_req.top_p,
                chat_req.top_k, chat_req.repeat_penalty, chat_req.stop
            );
            copyHcSelection(params,hc_selection);
            
            CompletionTimingData timing;
            std::string output = inference_engine_->complete(prompt, params, &timing);
            
            // Parse reasoning content from output
            auto reasoning_result = parseReasoningContent(output);
            std::string content = reasoning_result.regular_content;
            std::string reasoning_content = reasoning_result.reasoning_content;
            
            if (reasoning_result.has_reasoning) {
                std::cout << "[Server] Extracted reasoning content (" << reasoning_content.length() << " chars)" << std::endl;
            }
            
            // Extract tool calls if tools were provided (from the cleaned content)
            json tool_calls_json = nullptr;
            
            if (!chat_req.tools.empty()) {
                std::cout << "[Server DEBUG] Tools provided, extracting tool calls from output..." << std::endl;
                std::cout << "[Server DEBUG] Content length: " << content.length() << " chars" << std::endl;
                std::cout << "[Server DEBUG] First 200 chars: " << content.substr(0, std::min(size_t(200), content.length())) << std::endl;
                
                auto [extracted_tool_calls, cleaned_text] = extractToolCalls(content);
                std::cout << "[Server DEBUG] Extracted " << extracted_tool_calls.size() << " tool call(s)" << std::endl;
                
                if (!extracted_tool_calls.empty()) {
                    content = cleaned_text;
                    tool_calls_json = formatToolCallsForOpenAI(extracted_tool_calls);
                    std::cout << "[Server] Extracted " << extracted_tool_calls.size() << " tool call(s)" << std::endl;
                } else {
                    std::cout << "[Server DEBUG] No tool calls found in output" << std::endl;
                }
            } else {
                std::cout << "[Server DEBUG] No tools provided in request" << std::endl;
            }
            
            // Count prompt tokens; completion_tokens from timing data
            int prompt_tokens = inference_engine_->countTokens(prompt);
            int completion_tokens = timing.token_count;
            int total_tokens = prompt_tokens + completion_tokens;
            
            // Build message object
            json message = {
                {"role", "assistant"},
                {"content", content}
            };
            
            // Add reasoning_content if present
            if (reasoning_result.has_reasoning && !reasoning_content.empty()) {
                message["reasoning_content"] = reasoning_content;
            }
            
            if (!tool_calls_json.is_null()) {
                message["tool_calls"] = tool_calls_json;
            }
            
            json response = {
                {"id", "chatcmpl-" + std::to_string(std::time(nullptr))},
                {"object", "chat.completion"},
                {"created", std::time(nullptr)},
                {"model", model_id_},
                {"choices", {{
                    {"index", 0},
                    {"message", message},
                    {"finish_reason", "stop"}
                }}},
                {"usage", {
                    {"prompt_tokens", prompt_tokens},
                    {"completion_tokens", completion_tokens},
                    {"total_tokens", total_tokens},
                    {"completion_time_ms", timing.total_time_ms},
                    {"prefill_duration_ttft", timing.ttft_seconds},
                    {"decoding_speed_tps", timing.tps}
                }}
            };
            
            std::cout << "[Server] [OK] Chat completion generated (" << timing.total_time_ms << "ms)" << std::endl;
            addHcDispatch(response,timing);
            res.set_content(response.dump(), "application/json");
        }
        
    } catch (const json::exception& e) {
        res.status = 400;
        res.set_content(createErrorResponse("Invalid JSON: " + std::string(e.what()), 
                                          "parse_error").dump(), 
                       "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        res.set_content(createErrorResponse(e.what(), "internal_error").dump(), 
                       "application/json");
    }
}

void RyzenAIServer::handleMultimodalChat(const json& request_json,
                                         const ChatCompletionRequest& chat_req,
                                         const std::vector<std::string>& images,
                                         httplib::Response& res) {
    // Build the prompt strictly via the OGA jinja template so image placeholders
    // (<|vision_start|><|image_pad|><|vision_end|>) are emitted for each image.
    json messages_array = request_json.contains("messages") ? request_json["messages"] : json::array();
    std::string tools_json = chat_req.tools.empty() ? "" : chat_req.tools.dump();
    std::string prompt = inference_engine_->applyChatTemplateRaw(messages_array.dump(), tools_json);

    std::cout << "[Server] Multimodal chat request (images=" << images.size()
              << ", stream=" << chat_req.stream << ")" << std::endl;
    std::cout << "[Server DEBUG] MM prompt (first 300): "
              << prompt.substr(0, std::min(size_t(300), prompt.length())) << std::endl;

    GenerationParams params = createGenerationParams(
        chat_req.max_tokens, chat_req.temperature, chat_req.top_p,
        chat_req.top_k, chat_req.repeat_penalty, chat_req.stop);

    GenerationParams hc_selection; std::string hc_error;
    if (!parseHcSelection(request_json,hc_selection,hc_error)) {
        res.status=400; res.set_content(createErrorResponse(hc_error,"invalid_request").dump(),"application/json"); return;
    }
    copyHcSelection(params,hc_selection);

    auto escapeJson = [](const std::string& str) -> std::string {
        std::string e;
        e.reserve(str.size() + 8);
        for (char c : str) {
            switch (c) {
                case '\\': e += "\\\\"; break;
                case '"':  e += "\\\""; break;
                case '\n': e += "\\n";  break;
                case '\r': e += "\\r";  break;
                case '\t': e += "\\t";  break;
                default:   e += c;       break;
            }
        }
        return e;
    };

    const std::string model_id = model_id_;

    if (chat_req.stream) {
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_header("X-Accel-Buffering", "no");

        int prompt_tokens = inference_engine_->countTokens(prompt);

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, prompt, images, params, model_id, prompt_tokens, escapeJson](size_t offset, httplib::DataSink& sink) {
                if (offset > 0) return false;
                try {
                    int token_count = 0;
                    inference_engine_->streamCompleteMultimodal(prompt, images, params,
                        [&sink, model_id, &token_count, &escapeJson](const std::string& token, bool /*is_final*/) -> bool {
                            std::string chunk =
                                "data: {\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) +
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) +
                                ",\"model\":\"" + model_id +
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + escapeJson(token) +
                                "\"},\"finish_reason\":null}]}\n\n";
                            token_count++;
                            return sink.write(chunk.c_str(), chunk.size());
                        });

                    std::string final_chunk =
                        "data: {\"id\":\"chatcmpl-" + std::to_string(std::time(nullptr)) +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) +
                        ",\"model\":\"" + model_id +
                        "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]," +
                        "\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                        ",\"completion_tokens\":" + std::to_string(token_count) +
                        ",\"total_tokens\":" + std::to_string(prompt_tokens + token_count) + "}}\n\n";
                    sink.write(final_chunk.c_str(), final_chunk.size());
                    const char* done = "data: [DONE]\n\n";
                    sink.write(done, strlen(done));
                    sink.done();
                    std::cout << "[Server] [OK] Streamed " << token_count << " multimodal tokens" << std::endl;
                } catch (const std::exception& e) {
                    std::cerr << "[ERROR] Multimodal streaming failed: " << e.what() << std::endl;
                    json err = createErrorResponse(e.what(), "inference_error");
                    std::string es = "data: " + err.dump() + "\n\n";
                    sink.write(es.c_str(), es.size());
                    sink.done();
                }
                return true;
            });
        return;
    }

    // Non-streaming
    CompletionTimingData timing;
    int prompt_tokens = inference_engine_->countTokens(prompt);
    std::string content = inference_engine_->completeMultimodal(prompt, images, params, &timing);

    json response = {
        {"id", "chatcmpl-" + std::to_string(std::time(nullptr))},
        {"object", "chat.completion"},
        {"created", std::time(nullptr)},
        {"model", model_id},
        {"choices", json::array({
            {
                {"index", 0},
                {"message", {{"role", "assistant"}, {"content", content}}},
                {"finish_reason", "stop"}
            }
        })},
        {"usage", {
            {"prompt_tokens", prompt_tokens},
            {"completion_tokens", timing.token_count},
            {"total_tokens", prompt_tokens + timing.token_count},
            {"prefill_duration_ttft", timing.ttft_seconds},
            {"decoding_speed_tps", timing.tps}
        }}
    };
    addHcDispatch(response,timing);
    res.set_content(response.dump(), "application/json");
}

void RyzenAIServer::run() {
    running_ = true;

    std::cout << "\n";
    std::cout << "===============================================================\n";
    std::cout << "  Server running at: http://" << args_.host << ":" << args_.port << "\n";
    std::cout << "===============================================================\n";
    std::cout << "\n";
    std::cout << "Available endpoints:\n";
    std::cout << "  GET  http://" << args_.host << ":" << args_.port << "/health\n";
    std::cout << "  POST http://" << args_.host << ":" << args_.port << "/v1/completions\n";
    std::cout << "  POST http://" << args_.host << ":" << args_.port << "/v1/chat/completions\n";
    std::cout << "\n";
    std::cout << "Press Ctrl+C to stop the server\n";
    std::cout << "===============================================================\n\n";
    
    // Start listening
    if (!http_server_->listen(args_.host, args_.port)) {
        throw std::runtime_error("Failed to start server on " + args_.host + ":" + std::to_string(args_.port));
    }
}

void RyzenAIServer::handleResponses(const httplib::Request& req, httplib::Response& res) {
    try {
        // Parse request
        json request_json = json::parse(req.body);
        GenerationParams hc_selection; std::string hc_error;
        if (!parseHcSelection(request_json,hc_selection,hc_error)) {
            res.status=400;
            res.set_content(createErrorResponse(hc_error,"invalid_request").dump(),"application/json");
            return;
        }
        
        // Extract parameters (following ResponsesRequest format)
        bool stream = request_json.value("stream", false);
        std::string model = request_json.value("model", model_id_);
        int max_output_tokens = request_json.value("max_output_tokens", 512);
        float temperature = request_json.value("temperature", 1.0f);
        float repeat_penalty = request_json.value("repeat_penalty", 1.0f);
        int top_k = request_json.value("top_k", 40);
        float top_p = request_json.value("top_p", 0.9f);
        
        // Handle input - can be string or array of messages
        std::string prompt;
        if (request_json["input"].is_string()) {
            prompt = request_json["input"].get<std::string>();
        } else if (request_json["input"].is_array()) {
            // Apply chat template to messages array
            prompt = inference_engine_->applyChatTemplate(request_json["input"].dump());
        } else {
            res.status = 400;
            res.set_content(createErrorResponse("Input must be string or messages array", "invalid_request").dump(), 
                          "application/json");
            return;
        }
        
        std::cout << "[Server] Responses request (stream=" << stream << ")" << std::endl;
        
        if (stream) {
            // STREAMING RESPONSE: Use Responses API event format
            res.set_header("Content-Type", "text/event-stream");
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");
            
            GenerationParams params = createGenerationParams(
                max_output_tokens, temperature, top_p,
                top_k, repeat_penalty, {}
            );
            copyHcSelection(params,hc_selection);
            
            std::string model_name = model;
            
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, prompt, params, model_name](size_t offset, httplib::DataSink& sink) {
                    if (offset > 0) return false; // Only run once
                    
                    try {
                        // Send response.created event
                        std::string created_time = std::to_string(std::time(nullptr));
                        std::string created_event = 
                            "data: {\"type\":\"response.created\",\"sequence_number\":0,"
                            "\"response\":{\"id\":\"0\",\"model\":\"" + model_name + 
                            "\",\"created_at\":" + created_time + 
                            ",\"object\":\"response\",\"output\":[],"
                            "\"parallel_tool_calls\":true,\"tool_choice\":\"auto\",\"tools\":[]}}\n\n";
                        
                        if (!sink.write(created_event.c_str(), created_event.size())) {
                            std::cout << "[Server] Failed to write created event" << std::endl;
                            return false;
                        }
                        
                        // Accumulate full response for the completed event
                        std::string full_response;
                        
                        // Generate and send tokens in real-time
                        inference_engine_->streamComplete(prompt, params, 
                            [&sink, &full_response](const std::string& token, bool is_final) -> bool {
                                // Escape special characters for JSON
                                std::string escaped_token = token;
                                size_t pos = 0;
                                while ((pos = escaped_token.find('\\', pos)) != std::string::npos) {
                                    escaped_token.replace(pos, 1, "\\\\");
                                    pos += 2;
                                }
                                pos = 0;
                                while ((pos = escaped_token.find('"', pos)) != std::string::npos) {
                                    escaped_token.replace(pos, 1, "\\\"");
                                    pos += 2;
                                }
                                pos = 0;
                                while ((pos = escaped_token.find('\n', pos)) != std::string::npos) {
                                    escaped_token.replace(pos, 1, "\\n");
                                    pos += 2;
                                }
                                pos = 0;
                                while ((pos = escaped_token.find('\r', pos)) != std::string::npos) {
                                    escaped_token.replace(pos, 1, "\\r");
                                    pos += 2;
                                }
                                
                                // Accumulate unescaped token for final response
                                full_response += token;
                                
                                // Send response.output_text.delta event
                                std::string delta_event = 
                                    "data: {\"type\":\"response.output_text.delta\",\"sequence_number\":0,"
                                    "\"content_index\":0,\"delta\":\"" + escaped_token + 
                                    "\",\"item_id\":\"0\",\"output_index\":0}\n\n";
                                
                                if (!sink.write(delta_event.c_str(), delta_event.size())) {
                                    std::cout << "[Server] Client disconnected during streaming" << std::endl;
                                    return false; // Client disconnected, stop generation
                                }
                                return true; // Continue generation
                            }
                        );
                        
                        std::cout << "[Server] Token generation completed, sending final events" << std::endl;
                        
                        // Escape full_response for JSON
                        std::string escaped_full_response = full_response;
                        size_t pos = 0;
                        while ((pos = escaped_full_response.find('\\', pos)) != std::string::npos) {
                            escaped_full_response.replace(pos, 1, "\\\\");
                            pos += 2;
                        }
                        pos = 0;
                        while ((pos = escaped_full_response.find('"', pos)) != std::string::npos) {
                            escaped_full_response.replace(pos, 1, "\\\"");
                            pos += 2;
                        }
                        pos = 0;
                        while ((pos = escaped_full_response.find('\n', pos)) != std::string::npos) {
                            escaped_full_response.replace(pos, 1, "\\n");
                            pos += 2;
                        }
                        pos = 0;
                        while ((pos = escaped_full_response.find('\r', pos)) != std::string::npos) {
                            escaped_full_response.replace(pos, 1, "\\r");
                            pos += 2;
                        }
                        
                        // Send response.completed event
                        std::string completed_time = std::to_string(std::time(nullptr));
                        std::string completed_event = 
                            "data: {\"type\":\"response.completed\",\"sequence_number\":0,"
                            "\"response\":{\"id\":\"0\",\"model\":\"" + model_name + 
                            "\",\"created_at\":" + completed_time + 
                            ",\"object\":\"response\",\"output\":[{\"id\":\"0\",\"content\":[{"
                            "\"type\":\"output_text\",\"text\":\"" + escaped_full_response + 
                            "\",\"annotations\":[]}],\"role\":\"assistant\",\"status\":\"completed\","
                            "\"type\":\"message\"}],\"parallel_tool_calls\":true,"
                            "\"tool_choice\":\"auto\",\"tools\":[]}}\n\n";
                        
                        if (!sink.write(completed_event.c_str(), completed_event.size())) {
                            std::cout << "[Server] Failed to write completed event" << std::endl;
                            return false;
                        }
                        
                        // Send [DONE] marker
                        const char* done_msg = "data: [DONE]\n\n";
                        if (!sink.write(done_msg, strlen(done_msg))) {
                            std::cout << "[Server] Failed to write [DONE] marker" << std::endl;
                            return false;
                        }
                        
                        std::cout << "[Server] Streaming responses completed successfully" << std::endl;
                        return true;
                        
                    } catch (const std::exception& e) {
                        std::cerr << "[Server] Error in streaming responses: " << e.what() << std::endl;
                        std::string error_msg = "data: {\"error\":\"" + std::string(e.what()) + "\"}\n\n";
                        sink.write(error_msg.c_str(), error_msg.size());
                        return false;
                    }
                }
            );
            
        } else {
            // NON-STREAMING RESPONSE
            GenerationParams params = createGenerationParams(
                max_output_tokens, temperature, top_p,
                top_k, repeat_penalty, {}
            );
            copyHcSelection(params,hc_selection);
            
            CompletionTimingData timing;
            std::string generated_text = inference_engine_->complete(prompt, params, &timing);
            
            // Create Response object
            json response = {
                {"id", "0"},
                {"model", model},
                {"created_at", std::time(nullptr)},
                {"object", "response"},
                {"output", json::array({
                    {
                        {"id", "0"},
                        {"content", json::array({
                            {
                                {"type", "output_text"},
                                {"text", generated_text},
                                {"annotations", json::array()}
                            }
                        })},
                        {"role", "assistant"},
                        {"status", "completed"},
                        {"type", "message"}
                    }
                })},
                {"parallel_tool_calls", true},
                {"tool_choice", "auto"},
                {"tools", json::array()}
            };
            
            addHcDispatch(response,timing);
            res.set_content(response.dump(), "application/json");
            std::cout << "[Server] Non-streaming responses completed" << std::endl;
        }
        
    } catch (const json::exception& e) {
        std::cerr << "[Server] JSON parsing error: " << e.what() << std::endl;
        res.status = 400;
        res.set_content(createErrorResponse(e.what(), "invalid_request").dump(), "application/json");
    } catch (const std::exception& e) {
        std::cerr << "[Server] Error in responses: " << e.what() << std::endl;
        res.status = 500;
        res.set_content(createErrorResponse(e.what(), "internal_error").dump(), "application/json");
    }
}

void RyzenAIServer::stop() {
    if (running_) {
        std::cout << "\n[Server] Shutting down..." << std::endl;
        http_server_->stop();
        running_ = false;
    }
}

} // namespace ryzenai

