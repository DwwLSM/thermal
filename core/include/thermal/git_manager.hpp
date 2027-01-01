#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace thermal {

struct GitSnapshot final {
    bool valid{false};
    bool was_clean{false};
    std::string baseline_commit;
    std::string branch;
    std::string error;
};

struct GitRollbackResult final {
    bool ok{false};
    std::string diff_artifact_path;
    std::string error;
};

class GitSnapshotManager final {
public:
    explicit GitSnapshotManager(std::filesystem::path repo_root);

    [[nodiscard]] bool is_git_repo() const;
    [[nodiscard]] bool is_working_tree_clean() const;
    [[nodiscard]] GitSnapshot capture_baseline() const;

    // Saves current working-tree diff + untracked summary to diff_output_path for post-mortem inspection.
    [[nodiscard]] bool save_diff_artifact(const std::filesystem::path& diff_output_path) const;

    // Preserves diff artifact (if path provided) and resets tracked + untracked workspace files to baseline.
    [[nodiscard]] GitRollbackResult rollback_to_baseline(
        const GitSnapshot& snapshot,
        const std::optional<std::filesystem::path>& diff_output_path = std::nullopt) const;

private:
    struct ExecOut {
        int exit_code{-1};
        std::string stdout_text;
        std::string stderr_text;
    };

    [[nodiscard]] ExecOut run_git(const std::string& args) const;

    std::filesystem::path repo_root_;
};

}  // namespace thermal
