#include "thermal/git_manager.hpp"

#include <fstream>

#include "thermal/sandbox.hpp"

namespace thermal {

namespace {

std::string trim_newlines(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

}  // namespace

GitSnapshotManager::GitSnapshotManager(std::filesystem::path repo_root)
    : repo_root_(std::filesystem::weakly_canonical(repo_root)) {}

GitSnapshotManager::ExecOut GitSnapshotManager::run_git(const std::string& args) const {
    AllowlistSandbox sandbox;
    LocalCommandRunner runner(sandbox);
    CommandRequest req{};
    req.command = "git " + args;
    req.working_dir = repo_root_;
    req.timeout = std::chrono::milliseconds(15000);
    req.max_output_bytes = 262144;

    const std::vector<std::string> git_allowlist = {"git"};
    const auto res = runner.run(req, git_allowlist);
    return ExecOut{res.exit_code, res.stdout_text, res.stderr_text};
}

bool GitSnapshotManager::is_git_repo() const {
    const auto out = run_git("rev-parse --is-inside-work-tree");
    return out.exit_code == 0 && trim_newlines(out.stdout_text) == "true";
}

bool GitSnapshotManager::is_working_tree_clean() const {
    const auto out = run_git("status --porcelain");
    return out.exit_code == 0 && trim_newlines(out.stdout_text).empty();
}

GitSnapshot GitSnapshotManager::capture_baseline() const {
    GitSnapshot snap{};
    if (!is_git_repo()) {
        snap.error = "Workspace is not a Git repository";
        return snap;
    }

    const auto rev = run_git("rev-parse HEAD");
    if (rev.exit_code != 0) {
        snap.error = "Git repository has no baseline HEAD commit: " + trim_newlines(rev.stderr_text);
        return snap;
    }
    snap.baseline_commit = trim_newlines(rev.stdout_text);

    const auto br = run_git("rev-parse --abbrev-ref HEAD");
    if (br.exit_code == 0) {
        snap.branch = trim_newlines(br.stdout_text);
    }

    snap.was_clean = is_working_tree_clean();
    snap.valid = !snap.baseline_commit.empty();
    return snap;
}

bool GitSnapshotManager::save_diff_artifact(const std::filesystem::path& diff_output_path) const {
    if (!is_git_repo()) {
        return false;
    }
    if (diff_output_path.has_parent_path()) {
        std::filesystem::create_directories(diff_output_path.parent_path());
    }
    const auto status = run_git("status --short");
    const auto diff = run_git("diff HEAD");

    std::ofstream out(diff_output_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out << "# Thermal Git Diff Artifact\n\n";
    out << "## git status --short\n" << status.stdout_text << "\n";
    out << "## git diff HEAD\n" << diff.stdout_text << "\n";
    out.flush();
    return true;
}

GitRollbackResult GitSnapshotManager::rollback_to_baseline(
    const GitSnapshot& snapshot,
    const std::optional<std::filesystem::path>& diff_output_path) const {
    GitRollbackResult res{};
    if (!snapshot.valid || snapshot.baseline_commit.empty()) {
        res.ok = false;
        res.error = "Invalid Git baseline snapshot";
        return res;
    }

    if (diff_output_path.has_value()) {
        if (save_diff_artifact(*diff_output_path)) {
            res.diff_artifact_path = diff_output_path->generic_string();
        }
    }

    const auto reset_out = run_git("reset --hard " + snapshot.baseline_commit);
    if (reset_out.exit_code != 0) {
        res.ok = false;
        res.error = "git reset --hard failed: " + trim_newlines(reset_out.stderr_text);
        return res;
    }

    const auto clean_out = run_git("clean -fd -e runs");
    if (clean_out.exit_code != 0) {
        res.ok = false;
        res.error = "git clean -fd failed: " + trim_newlines(clean_out.stderr_text);
        return res;
    }

    res.ok = true;
    return res;
}

}  // namespace thermal
