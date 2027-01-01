#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include "thermal/git_manager.hpp"
#include "thermal/sandbox.hpp"

using namespace thermal;

namespace {

void write_file(const std::filesystem::path& p, const std::string& s) {
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << s;
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

void git_exec(const std::filesystem::path& ws, const std::string& args) {
    AllowlistSandbox sb;
    LocalCommandRunner runner(sb);
    CommandRequest req{};
    req.command = "git " + args;
    req.working_dir = ws;
    req.timeout = std::chrono::milliseconds(10000);
    auto r = runner.run(req, {"git"});
    assert(r.allowed && r.exit_code == 0);
}

void remove_dir_force(const std::filesystem::path& p) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(p, ec)) {
        std::filesystem::permissions(
            entry.path(),
            std::filesystem::perms::owner_write,
            std::filesystem::perm_options::add,
            ec);
    }
    std::filesystem::remove_all(p, ec);
}

}  // namespace

int main() {
    const auto ws = std::filesystem::temp_directory_path() / "thermal_test_git_rollback";
    remove_dir_force(ws);
    std::filesystem::create_directories(ws);

    write_file(ws / "src" / "app.txt", "baseline_v1\n");
    git_exec(ws, "init -b main");
    git_exec(ws, "config core.autocrlf false");
    git_exec(ws, "config user.name thermal-test");
    git_exec(ws, "config user.email thermal-test@local");
    git_exec(ws, "add -A");
    git_exec(ws, "commit -m baseline");

    GitSnapshotManager mgr(ws);
    assert(mgr.is_git_repo());
    assert(mgr.is_working_tree_clean());

    auto snap = mgr.capture_baseline();
    assert(snap.valid);
    assert(snap.was_clean);
    assert(!snap.baseline_commit.empty());

    // Dirty the working tree with tracked edit + untracked file
    write_file(ws / "src" / "app.txt", "broken_mutation_v2\n");
    write_file(ws / "stray_untracked.tmp", "junk\n");
    assert(!mgr.is_working_tree_clean());

    const auto diff_artifact = ws / "runs" / "rollback_test.diff";
    auto rb = mgr.rollback_to_baseline(snap, diff_artifact);
    assert(rb.ok);
    assert(std::filesystem::exists(diff_artifact));

    // Verify diff artifact captured the mutation
    const std::string diff_text = read_file(diff_artifact);
    assert(diff_text.find("broken_mutation_v2") != std::string::npos);

    // Verify tracked file restored & untracked file cleaned, while runs/ artifact preserved
    assert(read_file(ws / "src" / "app.txt") == "baseline_v1\n");
    assert(!std::filesystem::exists(ws / "stray_untracked.tmp"));
    assert(std::filesystem::exists(diff_artifact));

    remove_dir_force(ws);
    std::cout << "test_git_rollback PASSED\n";
    return 0;
}
