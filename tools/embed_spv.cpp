#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: embed_spv <input.spv> <symbol_name> <output.hpp>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "cannot open SPIR-V input: " << argv[1] << '\n';
        return 1;
    }
    const auto size = in.tellg();
    if (size < 20 || (size % 4) != 0) {
        std::cerr << "invalid SPIR-V byte size: " << size << '\n';
        return 1;
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / 4);
    if (!in.read(reinterpret_cast<char*>(words.data()), size)) {
        std::cerr << "failed reading SPIR-V input: " << argv[1] << '\n';
        return 1;
    }
    if (words[0] != 0x07230203u) {
        std::cerr << "invalid SPIR-V magic in " << argv[1] << '\n';
        return 1;
    }

    std::ofstream out(argv[3], std::ios::binary);
    if (!out) {
        std::cerr << "cannot open header output: " << argv[3] << '\n';
        return 1;
    }
    const std::string symbol = argv[2];
    out << "#pragma once\n#include <cstdint>\n\ninline constexpr std::uint32_t " << symbol << "[] = {\n";
    out << std::hex << std::setfill('0');
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (i % 8 == 0) out << "    ";
        out << "0x" << std::setw(8) << words[i] << "u";
        if (i + 1 < words.size()) out << ",";
        out << ((i % 8 == 7 || i + 1 == words.size()) ? "\n" : " ");
    }
    out << "};\n";
    out.close();
    if (!out) {
        std::cerr << "failed writing header output: " << argv[3] << '\n';
        return 1;
    }
    return 0;
}
