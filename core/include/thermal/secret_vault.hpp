#pragma once

#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace thermal {

struct SecretMetadata final {
    std::string name;
    std::string masked_preview;
    bool enabled{false};  // Whether child processes in the current session may receive this secret
    std::string updated_at;
    std::string storage_backend;

    [[nodiscard]] nlohmann::json to_json() const;
};

// Deterministic post-execute redactor that scrubs plaintext, URL-encoded, Base64,
// and Base64URL encodings of registered secrets from strings and JSON payloads.
class SecretRedactor final {
public:
    SecretRedactor() = default;
    explicit SecretRedactor(const std::vector<std::pair<std::string, std::string>>& secrets);

    void update_secrets(const std::vector<std::pair<std::string, std::string>>& secrets);
    [[nodiscard]] bool empty() const;

    [[nodiscard]] std::string redact_string(std::string_view input) const;
    void redact_json(nlohmann::json& j) const;

private:
    struct Pattern final {
        std::string needle;
        std::string replacement;
    };

    mutable std::mutex mu_;
    std::vector<Pattern> patterns_;
};

// Persistent local secret vault stored strictly outside project workspaces / Git repos.
// Desktop default: OS-native credential store (Windows Credential Manager / macOS Keychain)
// with OpenSSL AES-256-GCM encrypted file vault under ~/.thermal/ (or isolated test dir).
class SecretVault final {
public:
    // Default vault using OS-native credential store when available (unless THERMAL_VAULT_DIR
    // or THERMAL_CONFIG_DIR is set for isolated execution/testing).
    SecretVault();

    // Isolated directory vault (uses AES-256-GCM encrypted vault.enc inside vault_dir).
    explicit SecretVault(std::filesystem::path vault_dir, bool allow_os_keychain = false);

    [[nodiscard]] static std::filesystem::path default_vault_dir();
    [[nodiscard]] static std::string mask_value(std::string_view secret);
    [[nodiscard]] static std::optional<std::string> normalize_key_name(std::string_view raw_name);

    [[nodiscard]] std::string storage_backend_name() const;
    [[nodiscard]] std::filesystem::path vault_dir() const { return vault_dir_; }

    // Mutators (persist immediately; never write into workspace).
    bool set_secret(const std::string& raw_name, const std::string& value, bool enabled = true,
                    std::string* out_error = nullptr);
    bool set_enabled(const std::string& raw_name, bool enabled, std::string* out_error = nullptr);
    bool remove_secret(const std::string& raw_name, std::string* out_error = nullptr);

    // Safe read API for UI & LLM context (NEVER returns plaintext values).
    [[nodiscard]] std::vector<SecretMetadata> list_metadata() const;
    [[nodiscard]] std::vector<std::string> authorized_names() const;
    [[nodiscard]] std::string authorized_names_prompt_hint() const;

    // Execution-time blind injection API (for scrubbed child process env & redactor ONLY).
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> authorized_env_pairs() const;
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> all_secret_pairs_for_redaction() const;
    [[nodiscard]] SecretRedactor make_redactor() const;

private:
    struct MetaEntry final {
        std::string name;
        std::string masked_preview;
        bool enabled{false};
        std::string updated_at;
    };

    void load_locked();
    bool save_meta_locked() const;
    bool write_secret_value_locked(const std::string& name, const std::string& value);
    std::optional<std::string> read_secret_value_locked(const std::string& name) const;
    bool delete_secret_value_locked(const std::string& name);

    // AES-256-GCM encrypted file vault helpers (Linux / fallback / isolated test dirs).
    bool load_encrypted_map_locked(std::vector<std::pair<std::string, std::string>>& out_pairs) const;
    bool save_encrypted_map_locked(const std::vector<std::pair<std::string, std::string>>& pairs) const;
    bool ensure_vault_key_locked(std::string& out_key32) const;

    std::filesystem::path vault_dir_;
    bool use_os_keychain_{false};
    std::string backend_name_;
    mutable std::mutex mu_;
    std::vector<MetaEntry> entries_;
};

}  // namespace thermal
