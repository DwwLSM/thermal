#include <iostream>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "thermal/config.hpp"
#include "thermal/phase.hpp"
#include "thermal/sandbox.hpp"
#include "thermal/tier.hpp"

namespace {

void print_usage() {
    std::cout
        << "thermal v0.1.0 — Deterministic C++23 Agent Harness\n"
        << "Usage:\n"
        << "  thermal --version\n"
        << "  thermal --help\n"
        << "  thermal run --proposal <path> [--config <path>] [--mock]\n"
        << "  thermal serve [--port <port>] [--config <path>]\n"
        << "  thermal bench --suite <path>\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v") {
        nlohmann::json info{
            {"name", "thermal"},
            {"version", "0.1.0"},
            {"cpp_standard", __cplusplus},
            {"openssl_enabled", true},
            {"default_planner_tier", std::string(thermal::to_string(thermal::RunConfig{}.planner_tier))},
        };
        std::cout << info.dump(2) << '\n';
        return 0;
    }

    if (cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }

    // Touch SSLClient symbol to ensure OpenSSL linkage is verified from M0.
    if (cmd == "--probe-ssl") {
        httplib::SSLClient probe("127.0.0.1", 443);
        (void)probe;
        std::cout << "OpenSSL TLS client ready\n";
        return 0;
    }

    std::cerr << "Unknown or unimplemented subcommand in M0 skeleton: " << cmd << '\n';
    return 2;
}
