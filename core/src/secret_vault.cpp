#include "thermal/secret_vault.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_set>

#include <openssl/evp.h>
#include <openssl/rand.h>

#ifdef _WIN32
#include <windows.h>
#include <wincred.h>
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>
#else
#include <sys/stat.h>
#endif

namespace thermal {

namespace {

std::string get_env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string{};
}

std::string utc_now_iso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

std::string url_encode(std::string_view input, bool uppercase) {
    std::ostringstream oss;
    oss << std::hex << (uppercase ? std::uppercase : std::nouppercase) << std::setfill('0');
    for (unsigned char c : input) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            oss << static_cast<char>(c);
        } else {
            oss << '%' << std::setw(2) << static_cast<unsigned int>(c);
        }
    }
    return oss.str();
}

std::string base64_encode(std::string_view input, bool url_safe, bool pad) {
    static constexpr char kStd[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    static constexpr char kUrl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    const char* alphabet = url_safe ? kUrl : kStd;

    std::string out;
    out.reserve(((input.size() + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 3 <= input.size()) {
        const std::uint32_t v =
            (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8) |
            static_cast<std::uint32_t>(static_cast<unsigned char>(input[i + 2]));
        out.push_back(alphabet[(v >> 18) & 0x3F]);
        out.push_back(alphabet[(v >> 12) & 0x3F]);
        out.push_back(alphabet[(v >> 6) & 0x3F]);
        out.push_back(alphabet[v & 0x3F]);
        i += 3;
    }
    const std::size_t rem = input.size() - i;
    if (rem == 1) {
        const std::uint32_t v = static_cast<std::uint32_t>(static_cast<unsigned char>(input[i])) << 16;
        out.push_back(alphabet[(v >> 18) & 0x3F]);
        out.push_back(alphabet[(v >> 12) & 0x3F]);
        if (pad) {
            out.push_back('=');
            out.push_back('=');
        }
    } else if (rem == 2) {
        const std::uint32_t v =
            (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8);
        out.push_back(alphabet[(v >> 18) & 0x3F]);
        out.push_back(alphabet[(v >> 12) & 0x3F]);
        out.push_back(alphabet[(v >> 6) & 0x3F]);
        if (pad) {
            out.push_back('=');
        }
    }
    return out;
}

bool aes256_gcm_encrypt(
    const std::string& key32,
    const std::string& plaintext,
    std::string& out_blob) {
    if (key32.size() != 32) return false;
    std::array<unsigned char, 12> iv{};
    if (RAND_bytes(iv.data(), static_cast<int>(iv.size())) != 1) {
        return false;
    }

    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return false;

    std::string ciphertext(plaintext.size() + 16, '\0');
    int len = 0;
    int total_len = 0;
    std::array<unsigned char, 16> tag{};

    bool ok =
        EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) == 1 &&
        EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, static_cast<int>(iv.size()), nullptr) == 1 &&
        EVP_EncryptInit_ex(ctx, nullptr, nullptr,
                           reinterpret_cast<const unsigned char*>(key32.data()), iv.data()) == 1;

    if (ok && !plaintext.empty()) {
        ok = EVP_EncryptUpdate(
                 ctx, reinterpret_cast<unsigned char*>(ciphertext.data()), &len,
                 reinterpret_cast<const unsigned char*>(plaintext.data()),
                 static_cast<int>(plaintext.size())) == 1;
        total_len += len;
    }
    if (ok) {
        ok = EVP_EncryptFinal_ex(
                 ctx, reinterpret_cast<unsigned char*>(ciphertext.data()) + total_len, &len) == 1;
        total_len += len;
    }
    if (ok) {
        ok = EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, static_cast<int>(tag.size()),
                                 tag.data()) == 1;
    }
    EVP_CIPHER_CTX_free(ctx);

    if (!ok) return false;
    ciphertext.resize(static_cast<std::size_t>(total_len));

    // Binary envelope: "TQ4V" (4B) | IV (12B) | TAG (16B) | CIPHERTEXT
    out_blob.clear();
    out_blob.reserve(4 + iv.size() + tag.size() + ciphertext.size());
    out_blob.append("THV1", 4);
    out_blob.append(reinterpret_cast<const char*>(iv.data()), iv.size());
    out_blob.append(reinterpret_cast<const char*>(tag.data()), tag.size());
    out_blob.append(ciphertext);
    return true;
}

bool aes256_gcm_decrypt(
    const std::string& key32,
    const std::string& blob,
    std::string& out_plaintext) {
    if (key32.size() != 32 || blob.size() < 4 + 12 + 16) return false;
    if (blob.compare(0, 4, "THV1") != 0) return false;

    const unsigned char* iv = reinterpret_cast<const unsigned char*>(blob.data() + 4);
    const unsigned char* tag = reinterpret_cast<const unsigned char*>(blob.data() + 16);
    const unsigned char* ct = reinterpret_cast<const unsigned char*>(blob.data() + 32);
    const std::size_t ct_len = blob.size() - 32;

    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return false;

    std::string plain(ct_len + 16, '\0');
    int len = 0;
    int total_len = 0;

    bool ok =
        EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) == 1 &&
        EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) == 1 &&
        EVP_DecryptInit_ex(ctx, nullptr, nullptr,
                           reinterpret_cast<const unsigned char*>(key32.data()), iv) == 1;

    if (ok && ct_len > 0) {
        ok = EVP_DecryptUpdate(ctx, reinterpret_cast<unsigned char*>(plain.data()), &len,
                               ct, static_cast<int>(ct_len)) == 1;
        total_len += len;
    }
    if (ok) {
        ok = EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16,
                                 const_cast<unsigned char*>(tag)) == 1;
    }
    if (ok) {
        ok = EVP_DecryptFinal_ex(
                 ctx, reinterpret_cast<unsigned char*>(plain.data()) + total_len, &len) == 1;
        total_len += len;
    }
    EVP_CIPHER_CTX_free(ctx);

    if (!ok) return false;
    plain.resize(static_cast<std::size_t>(total_len));
    out_plaintext = std::move(plain);
    return true;
}

void restrict_file_permissions(const std::filesystem::path& p) {
#ifndef _WIN32
    (void)chmod(p.c_str(), 0600);
#else
    (void)p;
#endif
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

std::wstring wincred_target(const std::string& name) {
    return utf8_to_wide("Thermal:Secret:" + name);
}
#endif

}  // namespace

nlohmann::json SecretMetadata::to_json() const {
    return nlohmann::json{
        {"name", name},
        {"masked_preview", masked_preview},
        {"enabled", enabled},
        {"updated_at", updated_at},
        {"storage_backend", storage_backend},
    };
}

SecretRedactor::SecretRedactor(const std::vector<std::pair<std::string, std::string>>& secrets) {
    update_secrets(secrets);
}

void SecretRedactor::update_secrets(const std::vector<std::pair<std::string, std::string>>& secrets) {
    std::vector<Pattern> next;
    std::unordered_set<std::string> seen;

    auto add_variant = [&](const std::string& needle, const std::string& replacement) {
        if (needle.size() < 4) return;
        if (seen.insert(needle).second) {
            next.push_back(Pattern{needle, replacement});
        }
    };

    for (const auto& [name, value] : secrets) {
        if (name.empty() || value.size() < 4) continue;
        const std::string tag = "[REDACTED:" + name + "]";
        add_variant(value, tag);
        add_variant(url_encode(value, true), tag);
        add_variant(url_encode(value, false), tag);
        add_variant(base64_encode(value, false, true), tag);
        add_variant(base64_encode(value, false, false), tag);
        add_variant(base64_encode(value, true, false), tag);
    }

    // Longest needles first to avoid partial substring clobbering.
    std::sort(next.begin(), next.end(), [](const Pattern& a, const Pattern& b) {
        return a.needle.size() > b.needle.size();
    });

    std::lock_guard<std::mutex> lock(mu_);
    patterns_ = std::move(next);
}

bool SecretRedactor::empty() const {
    std::lock_guard<std::mutex> lock(mu_);
    return patterns_.empty();
}

std::string SecretRedactor::redact_string(std::string_view input) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (patterns_.empty() || input.empty()) {
        return std::string(input);
    }
    std::string out(input);
    for (const auto& pat : patterns_) {
        std::size_t pos = 0;
        while ((pos = out.find(pat.needle, pos)) != std::string::npos) {
            out.replace(pos, pat.needle.size(), pat.replacement);
            pos += pat.replacement.size();
        }
    }
    return out;
}

void SecretRedactor::redact_json(nlohmann::json& j) const {
    if (empty()) return;
    if (j.is_string()) {
        j = redact_string(j.get<std::string>());
    } else if (j.is_array()) {
        for (auto& el : j) {
            redact_json(el);
        }
    } else if (j.is_object()) {
        for (auto it = j.begin(); it != j.end(); ++it) {
            redact_json(it.value());
        }
    }
}

std::filesystem::path SecretVault::default_vault_dir() {
    const std::string vault_override = get_env_str("THERMAL_VAULT_DIR");
    if (!vault_override.empty()) {
        return std::filesystem::path(vault_override);
    }
    const std::string cfg_override = get_env_str("THERMAL_CONFIG_DIR");
    if (!cfg_override.empty()) {
        return std::filesystem::path(cfg_override);
    }
#ifdef _WIN32
    const std::string local_app_data = get_env_str("LOCALAPPDATA");
    if (!local_app_data.empty()) {
        return std::filesystem::path(local_app_data) / "Thermal";
    }
    const std::string user_profile = get_env_str("USERPROFILE");
    if (!user_profile.empty()) {
        return std::filesystem::path(user_profile) / ".thermal";
    }
    return std::filesystem::temp_directory_path() / "Thermal";
#else
    const std::string home = get_env_str("HOME");
    if (!home.empty()) {
        return std::filesystem::path(home) / ".thermal";
    }
    return std::filesystem::temp_directory_path() / ".thermal";
#endif
}

std::string SecretVault::mask_value(std::string_view secret) {
    if (secret.empty()) return {};
    static constexpr const char* kDots = "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2";
    if (secret.size() <= 7) {
        return kDots;
    }
    return std::string(secret.substr(0, 3)) + kDots + std::string(secret.substr(secret.size() - 3));
}

std::optional<std::string> SecretVault::normalize_key_name(std::string_view raw_name) {
    std::string cleaned;
    cleaned.reserve(raw_name.size());
    for (char c : raw_name) {
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        if (c == '-') {
            cleaned.push_back('_');
        } else {
            cleaned.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
    }
    if (cleaned.size() < 2 || cleaned.size() > 64) {
        return std::nullopt;
    }
    if (!(std::isalpha(static_cast<unsigned char>(cleaned[0])) || cleaned[0] == '_')) {
        return std::nullopt;
    }
    for (char c : cleaned) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
            return std::nullopt;
        }
    }
    return cleaned;
}

SecretVault::SecretVault()
    : SecretVault(
          default_vault_dir(),
          get_env_str("THERMAL_VAULT_DIR").empty() && get_env_str("THERMAL_CONFIG_DIR").empty()) {}

SecretVault::SecretVault(std::filesystem::path vault_dir, bool allow_os_keychain)
    : vault_dir_(std::move(vault_dir)) {
#if defined(_WIN32)
    use_os_keychain_ = allow_os_keychain;
    backend_name_ = use_os_keychain_ ? "windows-credential-manager" : "aes-256-gcm-file";
#elif defined(__APPLE__)
    use_os_keychain_ = allow_os_keychain;
    backend_name_ = use_os_keychain_ ? "macos-keychain" : "aes-256-gcm-file";
#else
    (void)allow_os_keychain;
    use_os_keychain_ = false;
    backend_name_ = "aes-256-gcm-file";
#endif
    std::lock_guard<std::mutex> lock(mu_);
    load_locked();
}

std::string SecretVault::storage_backend_name() const {
    return backend_name_;
}

void SecretVault::load_locked() {
    entries_.clear();
    const auto meta_path = vault_dir_ / "vault_meta.json";
    std::ifstream in(meta_path, std::ios::binary);
    if (!in.is_open()) return;
    try {
        nlohmann::json parsed;
        in >> parsed;
        if (parsed.is_object() && parsed.contains("secrets") && parsed["secrets"].is_array()) {
            for (const auto& item : parsed["secrets"]) {
                if (!item.is_object()) continue;
                MetaEntry e{};
                e.name = item.value("name", std::string{});
                e.masked_preview = item.value("masked_preview", std::string{});
                e.enabled = item.value("enabled", false);
                e.updated_at = item.value("updated_at", std::string{});
                if (!e.name.empty()) {
                    entries_.push_back(std::move(e));
                }
            }
        }
    } catch (...) {
        entries_.clear();
    }
}

bool SecretVault::save_meta_locked() const {
    std::error_code ec;
    std::filesystem::create_directories(vault_dir_, ec);
    const auto meta_path = vault_dir_ / "vault_meta.json";
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : entries_) {
        arr.push_back({
            {"name", e.name},
            {"masked_preview", e.masked_preview},
            {"enabled", e.enabled},
            {"updated_at", e.updated_at},
        });
    }
    std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out << nlohmann::json{{"version", 1}, {"backend", backend_name_}, {"secrets", std::move(arr)}}.dump(2)
        << '\n';
    out.flush();
    restrict_file_permissions(meta_path);
    return out.good();
}

bool SecretVault::ensure_vault_key_locked(std::string& out_key32) const {
    std::error_code ec;
    std::filesystem::create_directories(vault_dir_, ec);
    const auto key_path = vault_dir_ / "vault.key";
    if (std::filesystem::exists(key_path, ec)) {
        std::ifstream in(key_path, std::ios::binary);
        if (in.is_open()) {
            std::string buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (buf.size() == 32) {
                out_key32 = std::move(buf);
                return true;
            }
        }
    }

    std::array<unsigned char, 32> key{};
    if (RAND_bytes(key.data(), static_cast<int>(key.size())) != 1) {
        return false;
    }
    std::ofstream out(key_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(key.data()), static_cast<std::streamsize>(key.size()));
    out.flush();
    restrict_file_permissions(key_path);
    out_key32.assign(reinterpret_cast<const char*>(key.data()), key.size());
    return out.good();
}

bool SecretVault::load_encrypted_map_locked(
    std::vector<std::pair<std::string, std::string>>& out_pairs) const {
    out_pairs.clear();
    const auto enc_path = vault_dir_ / "vault.enc";
    std::error_code ec;
    if (!std::filesystem::exists(enc_path, ec)) {
        return true;
    }
    std::string key32;
    if (!ensure_vault_key_locked(key32)) return false;

    std::ifstream in(enc_path, std::ios::binary);
    if (!in.is_open()) return false;
    std::string blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string plain;
    if (!aes256_gcm_decrypt(key32, blob, plain)) {
        return false;
    }
    try {
        auto parsed = nlohmann::json::parse(plain);
        if (parsed.is_object()) {
            for (auto it = parsed.begin(); it != parsed.end(); ++it) {
                if (it.value().is_string()) {
                    out_pairs.emplace_back(it.key(), it.value().get<std::string>());
                }
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool SecretVault::save_encrypted_map_locked(
    const std::vector<std::pair<std::string, std::string>>& pairs) const {
    std::string key32;
    if (!ensure_vault_key_locked(key32)) return false;

    nlohmann::json obj = nlohmann::json::object();
    for (const auto& [k, v] : pairs) {
        obj[k] = v;
    }
    std::string blob;
    if (!aes256_gcm_encrypt(key32, obj.dump(), blob)) {
        return false;
    }

    const auto enc_path = vault_dir_ / "vault.enc";
    std::ofstream out(enc_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out.write(blob.data(), static_cast<std::streamsize>(blob.size()));
    out.flush();
    restrict_file_permissions(enc_path);
    return out.good();
}

bool SecretVault::write_secret_value_locked(const std::string& name, const std::string& value) {
#ifdef _WIN32
    if (use_os_keychain_) {
        std::wstring target = wincred_target(name);
        std::wstring user = utf8_to_wide(name);
        CREDENTIALW cred{};
        cred.Type = CRED_TYPE_GENERIC;
        cred.TargetName = target.data();
        cred.UserName = user.data();
        cred.CredentialBlobSize = static_cast<DWORD>(value.size());
        cred.CredentialBlob = reinterpret_cast<LPBYTE>(const_cast<char*>(value.data()));
        cred.Persist = CRED_PERSIST_LOCAL_MACHINE;
        if (CredWriteW(&cred, 0)) {
            return true;
        }
        // Fallback cleanly to encrypted vault file if CredMan fails in restricted/CI session.
        use_os_keychain_ = false;
        backend_name_ = "aes-256-gcm-file";
    }
#elif defined(__APPLE__)
    if (use_os_keychain_) {
        const std::string service = "com.upwardops.thermal.secret";
        CFStringRef cf_svc = CFStringCreateWithCString(nullptr, service.c_str(), kCFStringEncodingUTF8);
        CFStringRef cf_acct = CFStringCreateWithCString(nullptr, name.c_str(), kCFStringEncodingUTF8);
        CFDataRef cf_val = CFDataCreate(nullptr, reinterpret_cast<const UInt8*>(value.data()),
                                        static_cast<CFIndex>(value.size()));
        const void* del_keys[] = {kSecClass, kSecAttrService, kSecAttrAccount};
        const void* del_vals[] = {kSecClassGenericPassword, cf_svc, cf_acct};
        CFDictionaryRef del_query = CFDictionaryCreate(
            nullptr, del_keys, del_vals, 3, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        SecItemDelete(del_query);
        CFRelease(del_query);

        const void* add_keys[] = {kSecClass, kSecAttrService, kSecAttrAccount, kSecValueData};
        const void* add_vals[] = {kSecClassGenericPassword, cf_svc, cf_acct, cf_val};
        CFDictionaryRef add_query = CFDictionaryCreate(
            nullptr, add_keys, add_vals, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        OSStatus status = SecItemAdd(add_query, nullptr);
        CFRelease(add_query);
        CFRelease(cf_val);
        CFRelease(cf_acct);
        CFRelease(cf_svc);
        if (status == errSecSuccess) {
            return true;
        }
        use_os_keychain_ = false;
        backend_name_ = "aes-256-gcm-file";
    }
#endif

    std::vector<std::pair<std::string, std::string>> pairs;
    (void)load_encrypted_map_locked(pairs);
    bool updated = false;
    for (auto& [k, v] : pairs) {
        if (k == name) {
            v = value;
            updated = true;
            break;
        }
    }
    if (!updated) {
        pairs.emplace_back(name, value);
    }
    return save_encrypted_map_locked(pairs);
}

std::optional<std::string> SecretVault::read_secret_value_locked(const std::string& name) const {
#ifdef _WIN32
    if (use_os_keychain_) {
        std::wstring target = wincred_target(name);
        PCREDENTIALW pcred = nullptr;
        if (CredReadW(target.c_str(), CRED_TYPE_GENERIC, 0, &pcred) && pcred) {
            std::string val(reinterpret_cast<const char*>(pcred->CredentialBlob),
                            pcred->CredentialBlobSize);
            CredFree(pcred);
            return val;
        }
        return std::nullopt;
    }
#elif defined(__APPLE__)
    if (use_os_keychain_) {
        const std::string service = "com.upwardops.thermal.secret";
        CFStringRef cf_svc = CFStringCreateWithCString(nullptr, service.c_str(), kCFStringEncodingUTF8);
        CFStringRef cf_acct = CFStringCreateWithCString(nullptr, name.c_str(), kCFStringEncodingUTF8);
        const void* keys[] = {kSecClass, kSecAttrService, kSecAttrAccount, kSecReturnData, kSecMatchLimit};
        const void* vals[] = {kSecClassGenericPassword, cf_svc, cf_acct, kCFBooleanTrue, kSecMatchLimitOne};
        CFDictionaryRef query = CFDictionaryCreate(
            nullptr, keys, vals, 5, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFTypeRef result = nullptr;
        OSStatus status = SecItemCopyMatching(query, &result);
        CFRelease(query);
        CFRelease(cf_acct);
        CFRelease(cf_svc);
        if (status == errSecSuccess && result) {
            CFDataRef data = static_cast<CFDataRef>(result);
            std::string val(reinterpret_cast<const char*>(CFDataGetBytePtr(data)),
                            static_cast<std::size_t>(CFDataGetLength(data)));
            CFRelease(result);
            return val;
        }
        return std::nullopt;
    }
#endif

    std::vector<std::pair<std::string, std::string>> pairs;
    if (!load_encrypted_map_locked(pairs)) return std::nullopt;
    for (const auto& [k, v] : pairs) {
        if (k == name) return v;
    }
    return std::nullopt;
}

bool SecretVault::delete_secret_value_locked(const std::string& name) {
#ifdef _WIN32
    if (use_os_keychain_) {
        std::wstring target = wincred_target(name);
        (void)CredDeleteW(target.c_str(), CRED_TYPE_GENERIC, 0);
        return true;
    }
#elif defined(__APPLE__)
    if (use_os_keychain_) {
        const std::string service = "com.upwardops.thermal.secret";
        CFStringRef cf_svc = CFStringCreateWithCString(nullptr, service.c_str(), kCFStringEncodingUTF8);
        CFStringRef cf_acct = CFStringCreateWithCString(nullptr, name.c_str(), kCFStringEncodingUTF8);
        const void* keys[] = {kSecClass, kSecAttrService, kSecAttrAccount};
        const void* vals[] = {kSecClassGenericPassword, cf_svc, cf_acct};
        CFDictionaryRef query = CFDictionaryCreate(
            nullptr, keys, vals, 3, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        SecItemDelete(query);
        CFRelease(query);
        CFRelease(cf_acct);
        CFRelease(cf_svc);
        return true;
    }
#endif

    std::vector<std::pair<std::string, std::string>> pairs;
    (void)load_encrypted_map_locked(pairs);
    pairs.erase(std::remove_if(pairs.begin(), pairs.end(),
                               [&](const auto& kv) { return kv.first == name; }),
                pairs.end());
    return save_encrypted_map_locked(pairs);
}

bool SecretVault::set_secret(
    const std::string& raw_name,
    const std::string& value,
    bool enabled,
    std::string* out_error) {
    const auto norm = normalize_key_name(raw_name);
    if (!norm) {
        if (out_error) *out_error = "Invalid secret key name (use uppercase letters, digits, underscores, e.g. HF_TOKEN)";
        return false;
    }
    if (value.empty()) {
        if (out_error) *out_error = "Secret value must be non-empty";
        return false;
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (!write_secret_value_locked(*norm, value)) {
        if (out_error) *out_error = "Failed to persist secret to local vault";
        return false;
    }

    const std::string now = utc_now_iso();
    const std::string masked = mask_value(value);
    bool found = false;
    for (auto& e : entries_) {
        if (e.name == *norm) {
            e.masked_preview = masked;
            e.enabled = enabled;
            e.updated_at = now;
            found = true;
            break;
        }
    }
    if (!found) {
        entries_.push_back(MetaEntry{*norm, masked, enabled, now});
    }
    if (!save_meta_locked()) {
        if (out_error) *out_error = "Failed to save vault metadata";
        return false;
    }
    return true;
}

bool SecretVault::set_enabled(const std::string& raw_name, bool enabled, std::string* out_error) {
    const auto norm = normalize_key_name(raw_name);
    if (!norm) {
        if (out_error) *out_error = "Invalid secret key name";
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& e : entries_) {
        if (e.name == *norm) {
            e.enabled = enabled;
            return save_meta_locked();
        }
    }
    if (out_error) *out_error = "Secret not found: " + *norm;
    return false;
}

bool SecretVault::remove_secret(const std::string& raw_name, std::string* out_error) {
    const auto norm = normalize_key_name(raw_name);
    if (!norm) {
        if (out_error) *out_error = "Invalid secret key name";
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    const auto before = entries_.size();
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                  [&](const MetaEntry& e) { return e.name == *norm; }),
                   entries_.end());
    (void)delete_secret_value_locked(*norm);
    if (entries_.size() == before) {
        if (out_error) *out_error = "Secret not found: " + *norm;
        return false;
    }
    return save_meta_locked();
}

std::vector<SecretMetadata> SecretVault::list_metadata() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<SecretMetadata> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) {
        out.push_back(SecretMetadata{e.name, e.masked_preview, e.enabled, e.updated_at, backend_name_});
    }
    return out;
}

std::vector<std::string> SecretVault::authorized_names() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> names;
    for (const auto& e : entries_) {
        if (e.enabled) names.push_back(e.name);
    }
    return names;
}

std::string SecretVault::authorized_names_prompt_hint() const {
    const auto names = authorized_names();
    if (names.empty()) return {};
    std::ostringstream oss;
    oss << "Available secrets (blind-injected into authorized child processes only; values are never shown): ";
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << names[i];
    }
    return oss.str();
}

std::vector<std::pair<std::string, std::string>> SecretVault::authorized_env_pairs() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& e : entries_) {
        if (!e.enabled) continue;
        if (auto val = read_secret_value_locked(e.name); val.has_value() && !val->empty()) {
            out.emplace_back(e.name, *val);
        }
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> SecretVault::all_secret_pairs_for_redaction() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& e : entries_) {
        if (auto val = read_secret_value_locked(e.name); val.has_value() && !val->empty()) {
            out.emplace_back(e.name, *val);
        }
    }
    return out;
}

SecretRedactor SecretVault::make_redactor() const {
    return SecretRedactor(all_secret_pairs_for_redaction());
}

}  // namespace thermal
