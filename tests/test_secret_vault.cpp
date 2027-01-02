#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/http_server.hpp"
#include "thermal/jsonl_log.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/secret_vault.hpp"
#include "thermal/tools.hpp"

using namespace thermal;

namespace {

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return {};
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

}  // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "thermal_test_secret_vault";
    std::filesystem::remove_all(tmp);
    const auto vault_dir = tmp / "vault";
    const auto ws_dir = tmp / "workspace";
    std::filesystem::create_directories(ws_dir);

    const std::string fake_hf = "hf_TestSecretTokenExample123456ceM";
    const std::string fake_gh = "ghp_ExampleTokenWith+Slash/And=Eq99";

    // 1. Masking format & key name normalization
    assert(SecretVault::mask_value(fake_hf) == "hf_\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2" "ceM");
    assert(SecretVault::mask_value("short") == "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2");
    assert(SecretVault::normalize_key_name("hf-token") == std::optional<std::string>{"HF_TOKEN"});
    assert(!SecretVault::normalize_key_name("123bad").has_value());

    // 2. Encrypted persistence outside workspace (plaintext MUST NOT appear on disk)
    {
        SecretVault vault(vault_dir, /*allow_os_keychain=*/false);
        assert(vault.set_secret("HF_TOKEN", fake_hf, true));
        assert(vault.set_secret("GITHUB_TOKEN", fake_gh, false));

        const std::string meta_raw = read_file_str(vault_dir / "vault_meta.json");
        const std::string enc_raw = read_file_str(vault_dir / "vault.enc");
        assert(!meta_raw.empty());
        assert(!enc_raw.empty());
        assert(meta_raw.find(fake_hf) == std::string::npos);
        assert(meta_raw.find(fake_gh) == std::string::npos);
        assert(enc_raw.find(fake_hf) == std::string::npos);
        assert(enc_raw.find(fake_gh) == std::string::npos);
    }

    // Reload from disk & verify authorized vs disabled secrets
    {
        SecretVault reloaded(vault_dir, /*allow_os_keychain=*/false);
        const auto meta = reloaded.list_metadata();
        assert(meta.size() == 2);

        const auto auth_names = reloaded.authorized_names();
        assert(auth_names.size() == 1 && auth_names[0] == "HF_TOKEN");

        const auto hint = reloaded.authorized_names_prompt_hint();
        assert(hint.find("HF_TOKEN") != std::string::npos);
        assert(hint.find(fake_hf) == std::string::npos);
        assert(hint.find("GITHUB_TOKEN") == std::string::npos);

        const auto auth_env = reloaded.authorized_env_pairs();
        assert(auth_env.size() == 1);
        assert(auth_env[0].first == "HF_TOKEN");
        assert(auth_env[0].second == fake_hf);

        // 3. Post-execute redactor scrubs plaintext, URL-encoded, Base64, and Base64URL leaks
        auto redactor = std::make_shared<SecretRedactor>(reloaded.all_secret_pairs_for_redaction());

        // Plaintext
        const std::string plain_leak = "Authorization: Bearer " + fake_hf + " and " + fake_gh;
        const std::string plain_clean = redactor->redact_string(plain_leak);
        assert(plain_clean.find(fake_hf) == std::string::npos);
        assert(plain_clean.find(fake_gh) == std::string::npos);
        assert(plain_clean.find("[REDACTED:HF_TOKEN]") != std::string::npos);
        assert(plain_clean.find("[REDACTED:GITHUB_TOKEN]") != std::string::npos);

        // URL-encoded leak (fake_gh has +, /, =)
        const std::string url_leak = "token=ghp_ExampleTokenWith%2BSlash%2FAnd%3DEq99";
        const std::string url_clean = redactor->redact_string(url_leak);
        assert(url_clean.find("%2BSlash") == std::string::npos);
        assert(url_clean.find("[REDACTED:GITHUB_TOKEN]") != std::string::npos);

        // 4. Child process blind injection + stdout/stderr redaction (plaintext + base64) via AtomicToolRuntime
        OsSandbox sb;
        LocalCommandRunner runner(sb);
        CommandPolicyConfig cp{};
        cp.executing_allowlist = {"python"};
        AtomicToolRuntime tools(ws_dir, cp, runner);
        tools.set_secret_context(auth_env, redactor);

        auto idle = StateMachine::create_run("vault-run");
        auto planning = StateMachine::begin_planning(std::move(idle));
        auto [dr, pf] = tools.draft_plan(std::move(planning), {{"content", "# p\n"}});
        assert(dr.ok);
        auto audit = StateMachine::pass_prefilter(std::move(pf));
        auto exec_l1 = StateMachine::approve_intent_audit<TierL1>(std::move(audit));

        auto cmd_res = tools.run_cmd_executing(exec_l1, {{
            "command",
            "python -c \"import os, base64, sys; v=os.environ.get('HF_TOKEN',''); "
            "print('LEN=' + str(len(v))); print('RAW=' + v); "
            "print('B64=' + base64.b64encode(v.encode()).decode()); "
            "print('GH=' + os.environ.get('GITHUB_TOKEN','ABSENT')); "
            "sys.stderr.write('ERR=' + v)\"",
        }});
        assert(cmd_res.ok);
        assert(cmd_res.data["exit_code"] == 0);
        const std::string out = cmd_res.data["stdout"].get<std::string>();
        const std::string err = cmd_res.data["stderr"].get<std::string>();
        // Child actually received HF_TOKEN (length matches), did NOT receive disabled GITHUB_TOKEN
        assert(out.find("LEN=" + std::to_string(fake_hf.size())) != std::string::npos);
        assert(out.find("GH=ABSENT") != std::string::npos);
        // Neither plaintext nor Base64 leaked back in stdout or stderr!
        assert(out.find(fake_hf) == std::string::npos);
        assert(out.find("[REDACTED:HF_TOKEN]") != std::string::npos);
        assert(out.find("B64=[REDACTED:HF_TOKEN]") != std::string::npos);
        assert(err.find(fake_hf) == std::string::npos);
        assert(err.find("[REDACTED:HF_TOKEN]") != std::string::npos);

        // 5. JsonlEventLog redacts secrets before persisting to disk
        const auto log_path = tmp / "runs" / "vault_test.jsonl";
        JsonlEventLog log(log_path, "vault-run");
        log.set_redactor(redactor);
        log.append("execution", "tool_call", PhaseKind::ExecutingL1, TierKind::L1,
                   {{"stdout", "leaked " + fake_hf}, {"nested", {{"gh", fake_gh}}}});
        const std::string log_raw = read_file_str(log_path);
        assert(log_raw.find(fake_hf) == std::string::npos);
        assert(log_raw.find(fake_gh) == std::string::npos);
        assert(log_raw.find("[REDACTED:HF_TOKEN]") != std::string::npos);
        assert(log_raw.find("[REDACTED:GITHUB_TOKEN]") != std::string::npos);

        // 6. Toggle & delete work cleanly
        assert(reloaded.set_enabled("GITHUB_TOKEN", true));
        assert(reloaded.authorized_names().size() == 2);
        assert(reloaded.remove_secret("GITHUB_TOKEN"));
        assert(reloaded.list_metadata().size() == 1);
    }

    // 7. HTTP Bridge /api/secrets & /api/sandbox endpoints never return plaintext secret values
    {
        RunConfig cfg{};
        cfg.workspace_root = ws_dir;
        cfg.runs_dir = tmp / "http_runs";
        ThermalHttpServer srv(cfg, {}, tmp / "http_cfg" / "config.json");
        const int port = srv.start_async(0);
        assert(port > 0);

        httplib::Client cli("127.0.0.1", port);
        auto sb_res = cli.Get("/api/sandbox");
        assert(sb_res && sb_res->status == 200);
        auto sbj = nlohmann::json::parse(sb_res->body);
        assert(sbj["ok"] == true);
        assert(sbj["mode"] == "workspace-write");
        assert(sbj["capabilities"].contains("level"));

        auto add_res = cli.Post(
            "/api/secrets",
            nlohmann::json{{"name", "HF_TOKEN"}, {"value", fake_hf}, {"enabled", true}}.dump(),
            "application/json");
        assert(add_res && add_res->status == 200);
        assert(add_res->body.find(fake_hf) == std::string::npos);
        auto aj = nlohmann::json::parse(add_res->body);
        assert(aj["ok"] == true);
        assert(aj["secrets"].size() == 1);
        assert(aj["secrets"][0]["name"] == "HF_TOKEN");
        assert(aj["secrets"][0]["enabled"] == true);

        auto tog_res = cli.Post(
            "/api/secrets/toggle",
            nlohmann::json{{"name", "HF_TOKEN"}, {"enabled", false}}.dump(),
            "application/json");
        assert(tog_res && tog_res->status == 200);
        auto tj = nlohmann::json::parse(tog_res->body);
        assert(tj["secrets"][0]["enabled"] == false);

        auto del_res = cli.Post(
            "/api/secrets/delete",
            nlohmann::json{{"name", "HF_TOKEN"}}.dump(),
            "application/json");
        assert(del_res && del_res->status == 200);
        auto dj = nlohmann::json::parse(del_res->body);
        assert(dj["secrets"].empty());

        srv.stop();
    }

    std::filesystem::remove_all(tmp);
    std::cout << "test_secret_vault PASSED\n";
    return 0;
}
