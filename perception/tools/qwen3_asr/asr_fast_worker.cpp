// Persistent GGML CUDA ASR worker via transcribe.cpp (UTF-8 safe JSON protocol).
// Preserved verbatim alongside transcribe.cpp.patch to match the published
// wangxinghong/asr-qwen3-0.6b-q5-v1@c2d880ab binary (sha256 afc5d57c...).
// Note: Qwen3ASRAdapter only passes `audio`, `language`, `--n-ctx`, `--threads`,
// and `QWEN3_{FAST_LID,LID8,MIN_KV}`. The remaining benchmark-harness knobs
// (`prompt`, `itn`, `vocabulary`, `ASR_*`, `--backend`, `QWEN3_EN_*`) are unused
// in production and slated for removal on the next native binary rebuild.
#include "transcribe.h"
#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

namespace {

// UTF-8 validating JSON string escaper: invalid/truncated byte sequences emit \ufffd instead of corrupting UTF-8.
std::string json_escape(const char * s) {
    std::string out;
    if (!s) return out;
    const unsigned char * p = reinterpret_cast<const unsigned char *>(s);
    while (*p) {
        const unsigned char c = *p;
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                    else out += static_cast<char>(c);
                    break;
            }
            ++p;
        } else if ((c & 0xE0) == 0xC0 && c >= 0xC2 && (p[1] & 0xC0) == 0x80) {
            out.append(reinterpret_cast<const char *>(p), 2);
            p += 2;
        } else if ((c & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
            out.append(reinterpret_cast<const char *>(p), 3);
            p += 3;
        } else if ((c & 0xF8) == 0xF0 && c <= 0xF4 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) {
            out.append(reinterpret_cast<const char *>(p), 4);
            p += 4;
        } else {
            out += "\\ufffd";
            ++p;
        }
    }
    return out;
}

void skip_ws(const std::string & s, size_t & i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parse_json_string(const std::string & s, size_t & i, std::string & out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            char e = s[i++];
            switch (e) {
                case '"': out += '"'; break; case '\\': out += '\\'; break; case '/': out += '/'; break;
                case 'b': out += '\b'; break; case 'f': out += '\f'; break; case 'n': out += '\n'; break;
                case 'r': out += '\r'; break; case 't': out += '\t'; break;
                case 'u': {
                    if (i + 4 > s.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[i++]; cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) out += static_cast<char>(cp);
                    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
                    else { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
                    break;
                }
                default: return false;
            }
        } else out += c;
    }
    return false;
}

void skip_json_value(const std::string & s, size_t & i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { std::string tmp; parse_json_string(s, i, tmp); }
    else if (s[i] == '{' || s[i] == '[') {
        const char open = s[i++], close = (open == '{') ? '}' : ']';
        int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') { std::string tmp; parse_json_string(s, i, tmp); }
            else { if (s[i] == open) ++depth; else if (s[i] == close) --depth; ++i; }
        }
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
    }
}

struct Request {
    std::string audio, language, prompt;
    std::vector<std::string> vocabulary;
    int itn = -1;
};

bool parse_request(const std::string & line, Request & req) {
    size_t i = 0; skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') return false;
    ++i;
    while (i < line.size()) {
        skip_ws(line, i);
        if (i < line.size() && line[i] == '}') return !req.audio.empty();
        std::string key;
        if (!parse_json_string(line, i, key)) return false;
        skip_ws(line, i);
        if (i >= line.size() || line[i] != ':') return false;
        ++i; skip_ws(line, i);
        if (key == "audio") { if (!parse_json_string(line, i, req.audio)) return false; }
        else if (key == "language") {
            if (i < line.size() && line[i] == '"') parse_json_string(line, i, req.language);
            else skip_json_value(line, i);
        } else if (key == "prompt") {
            if (i < line.size() && line[i] == '"') parse_json_string(line, i, req.prompt);
            else skip_json_value(line, i);
        } else if (key == "itn") {
            if (line.compare(i, 4, "true") == 0) { req.itn = 1; i += 4; }
            else if (line.compare(i, 5, "false") == 0) { req.itn = 0; i += 5; }
            else skip_json_value(line, i);
        } else if (key == "vocabulary" && i < line.size() && line[i] == '[') {
            ++i;
            while (i < line.size()) {
                skip_ws(line, i);
                if (i < line.size() && line[i] == ']') { ++i; break; }
                std::string term;
                if (!parse_json_string(line, i, term)) return false;
                if (!term.empty()) req.vocabulary.push_back(std::move(term));
                skip_ws(line, i);
                if (i < line.size() && line[i] == ',') ++i;
            }
        } else skip_json_value(line, i);
        skip_ws(line, i);
        if (i < line.size() && line[i] == ',') ++i;
    }
    return !req.audio.empty();
}

std::string normalize_lang(std::string lang) {
    if (lang.empty() || lang == "auto") return "";
    // Normalize BCP-47 region suffix like fr-FR -> fr (leave non-ASCII Chinese names untouched).
    auto dash = lang.find('-');
    if (dash != std::string::npos && dash > 0 && dash <= 3) {
        lang = lang.substr(0, dash);
    }
    for (char & c : lang) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return (lang == "auto") ? "" : lang;
}

bool load_wav_16k_mono(const std::string & path, std::vector<float> & pcm, std::string & err) {
    unsigned int ch = 0, rate = 0; drwav_uint64 frames = 0;
    float * data = drwav_open_file_and_read_pcm_frames_f32(path.c_str(), &ch, &rate, &frames, nullptr);
    if (!data) { err = "failed to read wav: " + path; return false; }
    if (rate != 16000) { drwav_free(data, nullptr); err = "expected 16kHz wav, got " + std::to_string(rate); return false; }
    pcm.resize(static_cast<size_t>(frames));
    if (frames > 0) {
        if (ch <= 1) std::memcpy(pcm.data(), data, static_cast<size_t>(frames) * sizeof(float));
        else for (drwav_uint64 k = 0; k < frames; ++k) {
            float acc = 0.0f; for (unsigned int c = 0; c < ch; ++c) acc += data[k * ch + c];
            pcm[static_cast<size_t>(k)] = acc / static_cast<float>(ch);
        }
    }
    drwav_free(data, nullptr);
    return true;
}

double hwm_mib() {
    struct rusage ru {};
    return (getrusage(RUSAGE_SELF, &ru) == 0) ? static_cast<double>(ru.ru_maxrss) / 1024.0 : 0.0;
}
}  // namespace

int main(int argc, char ** argv) {
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [--n-ctx N] [--threads N] [--backend cuda|cpu]\n", argv[0]);
        return 2;
    }
    std::string model_path = argv[1];
    int32_t n_ctx = 2048; int n_threads = 2; std::string backend = "cuda";
    if (const char * v = std::getenv("ASR_N_CTX"); v && v[0]) n_ctx = std::atoi(v);
    if (const char * v = std::getenv("ASR_THREADS"); v && v[0]) n_threads = std::atoi(v);
    if (const char * v = std::getenv("ASR_BACKEND"); v && v[0]) backend = v;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
    }

    const auto t_load0 = Clock::now();
    struct transcribe_model_load_params lp; transcribe_model_load_params_init(&lp);
    lp.backend = (backend == "cpu") ? TRANSCRIBE_BACKEND_CPU : TRANSCRIBE_BACKEND_CUDA;
    struct transcribe_session_params sp; transcribe_session_params_init(&sp);
    sp.n_threads = n_threads; sp.n_ctx = n_ctx;

    struct transcribe_session * session = nullptr;
    transcribe_status st = transcribe_open(model_path.c_str(), &lp, &sp, &session);
    if (st != TRANSCRIBE_OK || !session) {
        std::printf("{\"ready\":false,\"gpu\":false,\"error\":\"%s\"}\n", json_escape(transcribe_status_string(st)).c_str());
        std::fflush(stdout);
        return 3;
    }
    const double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    std::printf("{\"ready\":true,\"gpu\":%s,\"worker_pid\":%d,\"load_s\":%.4f,\"n_ctx\":%d,\"threads\":%d,\"hwm_mib\":%.1f}\n",
                (lp.backend == TRANSCRIBE_BACKEND_CUDA) ? "true" : "false",
                static_cast<int>(getpid()), load_s, n_ctx, n_threads, hwm_mib());
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        Request req;
        if (!parse_request(line, req)) {
            std::printf("{\"text\":\"\",\"raw_text\":\"\",\"lang\":\"\",\"error\":\"invalid json\"}\n");
            std::fflush(stdout); continue;
        }
        std::vector<float> pcm; std::string wav_err;
        if (!load_wav_16k_mono(req.audio, pcm, wav_err)) {
            std::printf("{\"text\":\"\",\"raw_text\":\"\",\"lang\":\"\",\"error\":\"%s\"}\n", json_escape(wav_err.c_str()).c_str());
            std::fflush(stdout); continue;
        }
        if (pcm.empty()) {
            std::printf("{\"text\":\"\",\"raw_text\":\"\",\"lang\":\"\",\"decode_s\":0.0,\"mel_ms\":0.0,\"encode_ms\":0.0,\"decode_ms\":0.0,\"n_tokens\":0,\"tok_per_s\":0.0,\"truncated\":false,\"hwm_mib\":%.1f,\"error\":\"\"}\n", hwm_mib());
            std::fflush(stdout); continue;
        }
        struct transcribe_run_params rp; transcribe_run_params_init(&rp);
        std::string norm_lang = normalize_lang(req.language);
        if (!norm_lang.empty()) rp.language = norm_lang.c_str();
        if (!req.prompt.empty()) rp.prompt = req.prompt.c_str();
        if (req.itn == 0) rp.itn = TRANSCRIBE_ITN_MODE_OFF;
        else if (req.itn == 1) rp.itn = TRANSCRIBE_ITN_MODE_ON;
        std::vector<const char *> vocab_ptrs;
        if (!req.vocabulary.empty()) {
            vocab_ptrs.reserve(req.vocabulary.size());
            for (const auto & term : req.vocabulary) vocab_ptrs.push_back(term.c_str());
            rp.vocabulary = vocab_ptrs.data(); rp.n_vocabulary = static_cast<int32_t>(vocab_ptrs.size());
        }
        const auto t0 = Clock::now();
        transcribe_status r_st = transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), &rp);
        const double decode_s = std::chrono::duration<double>(Clock::now() - t0).count();
        const bool ok_or_partial = (r_st == TRANSCRIBE_OK || r_st == TRANSCRIBE_ERR_OUTPUT_TRUNCATED || r_st == TRANSCRIBE_ERR_OUTPUT_REPETITION);
        std::string text, raw_text, lang, err_str;
        bool truncated = false; int n_tokens = 0; float mel_ms = 0, encode_ms = 0, decode_ms = 0;
        if (ok_or_partial) {
            if (const char * t = transcribe_full_text(session)) text = t;
            if (const char * r = transcribe_raw_text(session)) raw_text = r;
            if (const char * l = transcribe_detected_language(session)) lang = l;
            truncated = (r_st != TRANSCRIBE_OK) || transcribe_was_truncated(session);
            n_tokens = transcribe_n_tokens(session);
            struct transcribe_timings tm; transcribe_timings_init(&tm);
            if (transcribe_get_timings(session, &tm) == TRANSCRIBE_OK) {
                mel_ms = tm.mel_ms; encode_ms = tm.encode_ms; decode_ms = tm.decode_ms;
            }
        } else err_str = transcribe_status_string(r_st);
        const double tok_per_s = (decode_ms > 0.1f && n_tokens > 0) ? (n_tokens * 1000.0 / decode_ms) : 0.0;
        std::printf(
            "{\"text\":\"%s\",\"raw_text\":\"%s\",\"lang\":\"%s\",\"decode_s\":%.4f,\"mel_ms\":%.2f,\"encode_ms\":%.2f,"
            "\"decode_ms\":%.2f,\"n_tokens\":%d,\"tok_per_s\":%.1f,\"truncated\":%s,\"hwm_mib\":%.1f,\"worker_pid\":%d,\"error\":\"%s\"}\n",
            json_escape(text.c_str()).c_str(), json_escape(raw_text.c_str()).c_str(), json_escape(lang.c_str()).c_str(),
            decode_s, mel_ms, encode_ms, decode_ms, n_tokens, tok_per_s, truncated ? "true" : "false",
            hwm_mib(), static_cast<int>(getpid()), json_escape(err_str.c_str()).c_str());
        std::fflush(stdout);
    }
    transcribe_close(session);
    return 0;
}
