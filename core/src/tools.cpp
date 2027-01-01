#include "thermal/tools.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <openssl/evp.h>

namespace thermal {

namespace {

std::string read_entire_file(const std::filesystem::path& p, bool& ok) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) {
        ok = false;
        return {};
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    ok = true;
    return oss.str();
}

bool should_skip_dir(const std::string& name) {
    return name == ".git" || name == "build" || name == "node_modules" || name == "runs";
}

bool is_protected_proposal(const std::string& rel) {
    return rel == "proposal.md";
}

bool is_plan_file(const std::string& rel) {
    return rel == "plan.md";
}

}  // namespace

std::string sha256_hex(std::string_view data) {
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_len = 0;

    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) {
        return {};
    }
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
              EVP_DigestUpdate(ctx, data.data(), data.size()) == 1 &&
              EVP_DigestFinal_ex(ctx, digest.data(), &digest_len) == 1;
    EVP_MD_CTX_free(ctx);

    if (!ok) {
        return {};
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < digest_len; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(digest[i]);
    }
    return oss.str();
}

AtomicToolRuntime::AtomicToolRuntime(
    std::filesystem::path workspace_root,
    CommandPolicyConfig command_policy,
    ICommandRunner& command_runner)
    : workspace_root_(std::filesystem::weakly_canonical(workspace_root)),
      command_policy_(std::move(command_policy)),
      command_runner_(command_runner) {}

void AtomicToolRuntime::set_approved_allowlist(const std::vector<std::string>& allowlist) {
    approved_allowlist_.clear();
    for (const auto& entry : allowlist) {
        if (auto norm = normalize_workspace_path(entry)) {
            approved_allowlist_.insert(*norm);
        }
    }
}

std::optional<std::string> AtomicToolRuntime::normalize_workspace_path(
    const std::string& raw_path,
    std::filesystem::path* out_abs) const {
    if (raw_path.empty()) {
        return std::nullopt;
    }

    std::filesystem::path candidate(raw_path);
    std::filesystem::path combined = candidate.is_absolute()
        ? candidate.lexically_normal()
        : (workspace_root_ / candidate).lexically_normal();

    // If the file or its parent exists, canonicalize to neutralize symlinks; otherwise weakly_canonical.
    std::error_code ec;
    std::filesystem::path resolved = std::filesystem::weakly_canonical(combined, ec);
    if (ec) {
        resolved = combined;
    }

    std::filesystem::path rel = resolved.lexically_relative(workspace_root_);
    if (rel.empty()) {
        return std::nullopt;
    }

    std::string rel_generic = rel.generic_string();
    if (rel_generic == "." || rel_generic == ".." ||
        rel_generic.rfind("../", 0) == 0 || rel.is_absolute()) {
        return std::nullopt;
    }

    if (out_abs) {
        *out_abs = resolved;
    }
    return rel_generic;
}

ToolResult AtomicToolRuntime::read_file(const nlohmann::json& args) {
    if (!args.is_object() || !args.contains("path") || !args["path"].is_string()) {
        return ToolResult::failure("read_file requires string argument 'path'");
    }

    std::filesystem::path abs_path;
    auto norm = normalize_workspace_path(args["path"].get<std::string>(), &abs_path);
    if (!norm) {
        return ToolResult::failure("Path escapes workspace root: " + args["path"].get<std::string>());
    }

    if (!std::filesystem::exists(abs_path)) {
        observations_[*norm] = FileObservation{*norm, "", false};
        return ToolResult::success(nlohmann::json{
            {"path", *norm},
            {"exists", false},
            {"content", ""},
            {"content_sha256", ""},
        });
    }

    if (std::filesystem::is_directory(abs_path)) {
        return ToolResult::failure("Path is a directory, not a file: " + *norm);
    }

    bool ok = false;
    std::string content = read_entire_file(abs_path, ok);
    if (!ok) {
        return ToolResult::failure("Failed to read file: " + *norm);
    }

    const std::string hash = sha256_hex(content);
    observations_[*norm] = FileObservation{*norm, hash, true};

    return ToolResult::success(nlohmann::json{
        {"path", *norm},
        {"exists", true},
        {"content", content},
        {"content_sha256", hash},
        {"bytes", content.size()},
    });
}

ToolResult AtomicToolRuntime::search_repo(const nlohmann::json& args) {
    if (!args.is_object() || !args.contains("query") || !args["query"].is_string()) {
        return ToolResult::failure("search_repo requires string argument 'query'");
    }
    const std::string query = args["query"].get<std::string>();
    if (query.empty()) {
        return ToolResult::failure("search_repo 'query' must be non-empty");
    }

    const std::size_t max_results = std::min<std::size_t>(
        args.value("max_results", std::size_t{50}), std::size_t{200});
    const std::size_t max_bytes = std::min<std::size_t>(
        args.value("max_bytes", std::size_t{16384}), std::size_t{65536});

    std::filesystem::path search_root = workspace_root_;
    if (args.contains("path") && args["path"].is_string() && !args["path"].get<std::string>().empty()) {
        std::filesystem::path abs_sub;
        auto norm = normalize_workspace_path(args["path"].get<std::string>(), &abs_sub);
        if (!norm) {
            return ToolResult::failure("search_repo 'path' escapes workspace root");
        }
        search_root = abs_sub;
    }

    nlohmann::json matches = nlohmann::json::array();
    std::size_t total_bytes = 0;
    bool truncated = false;

    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(search_root, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        const auto& entry = *it;
        if (entry.is_directory(ec)) {
            if (should_skip_dir(entry.path().filename().string())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }

        const auto rel = entry.path().lexically_relative(workspace_root_).generic_string();
        std::ifstream in(entry.path());
        if (!in.is_open()) {
            continue;
        }

        std::string line;
        std::size_t line_no = 0;
        while (std::getline(in, line)) {
            ++line_no;
            if (line.find(query) != std::string::npos) {
                if (matches.size() >= max_results) {
                    truncated = true;
                    break;
                }
                if (line.size() > 300) {
                    line.resize(300);
                }
                const std::size_t added = rel.size() + line.size() + 32;
                if (total_bytes + added > max_bytes) {
                    truncated = true;
                    break;
                }
                total_bytes += added;
                matches.push_back(nlohmann::json{
                    {"path", rel},
                    {"line", line_no},
                    {"text", line},
                });
            }
        }
        if (truncated) {
            break;
        }
    }

    return ToolResult::success(nlohmann::json{
        {"query", query},
        {"matches", matches},
        {"count", matches.size()},
        {"truncated", truncated},
    });
}

ToolResult AtomicToolRuntime::run_cmd_planning(
    const PhaseToken<phase::Planning>& token,
    const nlohmann::json& args) {
    (void)token;
    return run_cmd_impl(args, command_policy_.planning_read_only_allowlist, true);
}

ToolResult AtomicToolRuntime::run_cmd_impl(
    const nlohmann::json& args,
    const std::vector<std::string>& allowlist,
    bool read_only) {
    if (!args.is_object() || !args.contains("command") || !args["command"].is_string()) {
        return ToolResult::failure("run_cmd requires string argument 'command'");
    }

    CommandRequest req{};
    req.command = args["command"].get<std::string>();
    req.working_dir = workspace_root_;
    req.timeout = std::chrono::milliseconds(
        args.value("timeout_ms", command_policy_.default_timeout_ms));
    req.max_output_bytes = command_policy_.max_output_bytes;
    req.read_only_phase = read_only;

    const auto res = command_runner_.run(req, allowlist);
    if (!res.allowed) {
        return ToolResult::failure(res.rejection_reason);
    }

    return ToolResult::success(nlohmann::json{
        {"command", req.command},
        {"exit_code", res.exit_code},
        {"timed_out", res.timed_out},
        {"output_truncated", res.output_truncated},
        {"stdout", res.stdout_text},
        {"stderr", res.stderr_text},
        {"duration_ms", res.duration_ms},
    });
}

ToolResult AtomicToolRuntime::write_plan_file(const std::string& content) {
    const std::filesystem::path plan_path = workspace_root_ / "plan.md";
    std::ofstream out(plan_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return ToolResult::failure("Failed to write plan.md");
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();

    const std::string hash = sha256_hex(content);
    observations_["plan.md"] = FileObservation{"plan.md", hash, true};
    return ToolResult::success(nlohmann::json{
        {"path", "plan.md"},
        {"bytes", content.size()},
        {"content_sha256", hash},
    });
}

std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> AtomicToolRuntime::draft_plan(
    PhaseToken<phase::Planning>&& token,
    const nlohmann::json& args) {
    return invoke_draft_plan(std::move(token), args, [this](const nlohmann::json& a) -> ToolResult {
        if (!a.is_object() || !a.contains("content") || !a["content"].is_string() ||
            a["content"].get<std::string>().empty()) {
            return ToolResult::failure("draft_plan requires non-empty string argument 'content'");
        }
        return write_plan_file(a["content"].get<std::string>());
    });
}

ToolResult AtomicToolRuntime::edit_file_impl(const nlohmann::json& args, TierKind tier) {
    if (!args.is_object() || !args.contains("path") || !args["path"].is_string()) {
        return ToolResult::failure("edit_file requires string argument 'path'");
    }

    std::filesystem::path abs_path;
    auto norm = normalize_workspace_path(args["path"].get<std::string>(), &abs_path);
    if (!norm) {
        return ToolResult::failure("edit_file path escapes workspace root: " +
                                   args["path"].get<std::string>());
    }

    // Hard gate 1: Physically reject edits to proposal.md.
    if (is_protected_proposal(*norm)) {
        return ToolResult::failure("Protected intent file proposal.md cannot be modified by edit_file");
    }

    // Hard gate 2: Physically reject edits to plan.md during Executing
    // (L1 may never edit plan.md; L2 must use update_plan to trigger PreFilterCheck -> IntentAudit).
    if (is_plan_file(*norm)) {
        if (tier == TierKind::L1) {
            return ToolResult::failure("Tier L1 is physically forbidden from modifying plan.md");
        }
        return ToolResult::failure("Use update_plan (not edit_file) to modify plan.md so verification resets");
    }

    // Hard gate 3: Diff-path allowlist from approved plan.md.
    if (approved_allowlist_.find(*norm) == approved_allowlist_.end()) {
        return ToolResult::failure("Path not in approved plan.md allowlist: " + *norm);
    }

    // Hard gate 4: Read-before-edit observation map + hash verification.
    auto obs_it = observations_.find(*norm);
    if (obs_it == observations_.end()) {
        return ToolResult::failure("Read-before-edit gate: must call read_file on '" + *norm + "' first");
    }

    const FileObservation& obs = obs_it->second;
    const bool currently_exists = std::filesystem::exists(abs_path);
    std::string current_content;

    if (obs.exists) {
        if (!currently_exists) {
            return ToolResult::failure("Observed file disappeared on disk before edit: " + *norm);
        }
        bool ok = false;
        current_content = read_entire_file(abs_path, ok);
        if (!ok) {
            return ToolResult::failure("Failed to re-read file for hash verification: " + *norm);
        }
        if (sha256_hex(current_content) != obs.content_sha256) {
            return ToolResult::failure("Read-before-edit hash mismatch (stale observation) for: " + *norm);
        }
    } else {
        if (currently_exists) {
            return ToolResult::failure("File was observed absent but now exists on disk: " + *norm);
        }
    }

    std::string next_content;
    if (args.contains("old_text") && args.contains("new_text") &&
        args["old_text"].is_string() && args["new_text"].is_string()) {
        if (!obs.exists) {
            return ToolResult::failure("Cannot apply old_text/new_text patch to non-existent file: " + *norm);
        }
        const std::string old_text = args["old_text"].get<std::string>();
        const std::string new_text = args["new_text"].get<std::string>();
        const std::size_t pos = current_content.find(old_text);
        if (pos == std::string::npos) {
            return ToolResult::failure("old_text not found in file: " + *norm);
        }
        next_content = current_content;
        next_content.replace(pos, old_text.size(), new_text);
    } else if (args.contains("content") && args["content"].is_string()) {
        next_content = args["content"].get<std::string>();
    } else {
        return ToolResult::failure("edit_file requires either ('old_text' and 'new_text') or 'content'");
    }

    if (abs_path.has_parent_path()) {
        std::filesystem::create_directories(abs_path.parent_path());
    }

    std::ofstream out(abs_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return ToolResult::failure("Failed to write file: " + *norm);
    }
    out.write(next_content.data(), static_cast<std::streamsize>(next_content.size()));
    out.flush();

    const bool was_created = !obs.exists;
    const std::string new_hash = sha256_hex(next_content);
    observations_[*norm] = FileObservation{*norm, new_hash, true};

    return ToolResult::success(nlohmann::json{
        {"path", *norm},
        {"bytes", next_content.size()},
        {"content_sha256", new_hash},
        {"created", was_created},
    });
}

std::pair<ToolResult, PhaseToken<phase::Escalated>> AtomicToolRuntime::escalate(
    PhaseToken<phase::Executing<TierL1>>&& token,
    const nlohmann::json& args) {
    return invoke_escalate(std::move(token), args, [](const nlohmann::json& a) -> ToolResult {
        if (!a.is_object() ||
            !a.contains("observed_facts") || !a["observed_facts"].is_array() || a["observed_facts"].empty() ||
            !a.contains("conflict_point") || !a["conflict_point"].is_string() ||
            a["conflict_point"].get<std::string>().empty() ||
            !a.contains("blocker") || !a["blocker"].is_string() ||
            a["blocker"].get<std::string>().empty()) {
            return ToolResult::failure(
                "escalate requires non-empty observed_facts[], conflict_point, and blocker");
        }
        EscalationReport report{};
        for (const auto& f : a["observed_facts"]) {
            if (f.is_string()) {
                report.observed_facts.push_back(f.get<std::string>());
            }
        }
        if (report.observed_facts.empty()) {
            return ToolResult::failure("escalate observed_facts must contain string items");
        }
        report.conflict_point = a["conflict_point"].get<std::string>();
        report.blocker = a["blocker"].get<std::string>();
        return ToolResult::success(report.to_json());
    });
}

std::pair<ToolResult, PhaseToken<phase::PreFilterCheck>> AtomicToolRuntime::update_plan(
    PhaseToken<phase::Executing<TierL2>>&& token,
    const nlohmann::json& args) {
    return invoke_update_plan(std::move(token), args, [this](const nlohmann::json& a) -> ToolResult {
        if (!a.is_object() || !a.contains("content") || !a["content"].is_string() ||
            a["content"].get<std::string>().empty()) {
            return ToolResult::failure("update_plan requires non-empty string 'content'");
        }
        if (!a.contains("citations") || !a["citations"].is_array() || a["citations"].empty()) {
            return ToolResult::failure("update_plan requires non-empty grounded 'citations' array");
        }
        auto res = write_plan_file(a["content"].get<std::string>());
        if (res.ok) {
            res.data["citations"] = a["citations"];
        }
        return res;
    });
}

ToolDispatchTable<TierL1> AtomicToolRuntime::make_l1_dispatch(
    const PhaseToken<phase::Executing<TierL1>>& token) {
    ToolDispatchTable<TierL1> table{};
    table.read_file = [this](const nlohmann::json& a) { return read_file(a); };
    table.search_repo = [this](const nlohmann::json& a) { return search_repo(a); };
    table.edit_file = [this, &token](const nlohmann::json& a) { return edit_file(token, a); };
    table.run_cmd = [this, &token](const nlohmann::json& a) { return run_cmd_executing(token, a); };
    table.escalate = [](const nlohmann::json& a) {
        if (!a.is_object() || !a.contains("conflict_point")) {
            return ToolResult::failure("escalate payload incomplete");
        }
        return ToolResult::success(a);
    };
    return table;
}

ToolDispatchTable<TierL2> AtomicToolRuntime::make_l2_dispatch(
    const PhaseToken<phase::Executing<TierL2>>& token) {
    ToolDispatchTable<TierL2> table{};
    table.read_file = [this](const nlohmann::json& a) { return read_file(a); };
    table.search_repo = [this](const nlohmann::json& a) { return search_repo(a); };
    table.edit_file = [this, &token](const nlohmann::json& a) { return edit_file(token, a); };
    table.run_cmd = [this, &token](const nlohmann::json& a) { return run_cmd_executing(token, a); };
    table.update_plan = [this](const nlohmann::json& a) {
        if (!a.is_object() || !a.contains("content") || !a["content"].is_string()) {
            return ToolResult::failure("update_plan requires string 'content'");
        }
        return write_plan_file(a["content"].get<std::string>());
    };
    table.expand_allowlist = [this](const nlohmann::json& a) {
        if (!a.is_object() || !a.contains("paths") || !a["paths"].is_array()) {
            return ToolResult::failure("expand_allowlist requires 'paths' array");
        }
        std::vector<std::string> next(approved_allowlist_.begin(), approved_allowlist_.end());
        for (const auto& p : a["paths"]) {
            if (p.is_string()) {
                next.push_back(p.get<std::string>());
            }
        }
        set_approved_allowlist(next);
        return ToolResult::success(nlohmann::json{{"allowlist_size", approved_allowlist_.size()}});
    };
    return table;
}

}  // namespace thermal
