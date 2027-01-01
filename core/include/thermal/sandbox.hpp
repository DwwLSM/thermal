#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace thermal {

struct CommandRequest final {
    std::string command;
    std::filesystem::path working_dir;
    std::chrono::milliseconds timeout{30000};
    std::size_t max_output_bytes{32768};
    bool read_only_phase{false};
};

struct CommandResult final {
    bool allowed{false};
    bool timed_out{false};
    bool output_truncated{false};
    int exit_code{-1};
    std::string stdout_text;
    std::string stderr_text;
    std::string rejection_reason;
    std::int64_t duration_ms{0};
};

// Future OS-level isolation seam (MVP: local allowlist/timeout; post-MVP: bwrap / Seatbelt / Windows ACL).
class ISandbox {
public:
    virtual ~ISandbox() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual bool is_command_allowed(
        const std::string& command,
        const std::vector<std::string>& allowlist) const = 0;
};

class ICommandRunner {
public:
    virtual ~ICommandRunner() = default;
    [[nodiscard]] virtual CommandResult run(
        const CommandRequest& request,
        const std::vector<std::string>& allowlist) = 0;
};

class AllowlistSandbox final : public ISandbox {
public:
    [[nodiscard]] std::string name() const override { return "local-allowlist"; }
    [[nodiscard]] bool is_command_allowed(
        const std::string& command,
        const std::vector<std::string>& allowlist) const override;
};

class LocalCommandRunner final : public ICommandRunner {
public:
    explicit LocalCommandRunner(const ISandbox& sandbox) : sandbox_(sandbox) {}

    [[nodiscard]] CommandResult run(
        const CommandRequest& request,
        const std::vector<std::string>& allowlist) override;

private:
    const ISandbox& sandbox_;
};

}  // namespace thermal
