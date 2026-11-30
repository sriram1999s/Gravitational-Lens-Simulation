#include "ply_loader.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

struct Prop {
    std::string name;
    std::string type;      // scalar type, or "list"
    int size = 0;          // bytes for scalar types
};

struct Element {
    std::string name;
    size_t count = 0;
    std::vector<Prop> props;
};

int type_size(const std::string& t)
{
    if (t == "char"  || t == "int8"   || t == "uchar"  || t == "uint8")  return 1;
    if (t == "short" || t == "int16"  || t == "ushort" || t == "uint16") return 2;
    if (t == "int"   || t == "int32"  || t == "uint"   || t == "uint32" ||
        t == "float" || t == "float32")                                  return 4;
    if (t == "double"|| t == "float64")                                  return 8;
    return 0;
}

// Read one little-endian scalar of type `t` from `p` and convert to double.
double read_scalar(const char* p, const std::string& t)
{
    if (t == "float" || t == "float32") { float v;   std::memcpy(&v, p, 4); return v; }
    if (t == "double"|| t == "float64") { double v;  std::memcpy(&v, p, 8); return v; }
    if (t == "int"   || t == "int32")   { int32_t v; std::memcpy(&v, p, 4); return v; }
    if (t == "uint"  || t == "uint32")  { uint32_t v;std::memcpy(&v, p, 4); return v; }
    if (t == "short" || t == "int16")   { int16_t v; std::memcpy(&v, p, 2); return v; }
    if (t == "ushort"|| t == "uint16")  { uint16_t v;std::memcpy(&v, p, 2); return v; }
    if (t == "char"  || t == "int8")    { return (double)(int8_t)p[0]; }
    return (double)(uint8_t)p[0];
}

std::string trim_cr(std::string s)
{
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

} // namespace

bool load_ply(const std::string& path, PlyPoints& out, std::string& err)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }

    // ---- header ----
    std::string line;
    std::getline(f, line);
    if (trim_cr(line) != "ply") { err = "not a PLY file (missing 'ply' magic)"; return false; }

    std::string format;
    std::vector<Element> elems;
    while (std::getline(f, line)) {
        line = trim_cr(line);
        std::istringstream ss(line);
        std::string kw; ss >> kw;
        if (kw == "format") {
            ss >> format;
        } else if (kw == "element") {
            Element e; ss >> e.name >> e.count;
            elems.push_back(e);
        } else if (kw == "property") {
            if (elems.empty()) { err = "property before any element"; return false; }
            Prop pr; ss >> pr.type;
            if (pr.type == "list") {
                std::string ct, it; ss >> ct >> it >> pr.name;
            } else {
                ss >> pr.name;
                pr.size = type_size(pr.type);
                if (!pr.size) { err = "unknown property type '" + pr.type + "'"; return false; }
            }
            elems.back().props.push_back(pr);
        } else if (kw == "end_header") {
            break;
        }
        // comment / obj_info / blank lines are ignored
    }

    const bool ascii = (format == "ascii");
    if (!ascii && format != "binary_little_endian") {
        err = "unsupported PLY format '" + format + "' (need ascii or binary_little_endian)";
        return false;
    }

    // ---- find vertex element and the x/y/z columns ----
    int vi = -1;
    for (size_t i = 0; i < elems.size(); ++i) if (elems[i].name == "vertex") { vi = (int)i; break; }
    if (vi < 0) { err = "no 'vertex' element in header"; return false; }

    const Element& V = elems[vi];
    int ix = -1, iy = -1, iz = -1, ik = -1;
    for (size_t j = 0; j < V.props.size(); ++j) {
        if (V.props[j].type == "list") { err = "list property inside vertex element is not supported"; return false; }
        if (V.props[j].name == "x") ix = (int)j;
        if (V.props[j].name == "y") iy = (int)j;
        if (V.props[j].name == "z") iz = (int)j;
        if (V.props[j].name == "k") ik = (int)j;
    }
    if (ix < 0 || iy < 0 || iz < 0) { err = "vertex element lacks x, y or z"; return false; }

    // ---- skip elements that come before vertex ----
    for (int i = 0; i < vi; ++i) {
        const Element& E = elems[i];
        if (ascii) {
            for (size_t r = 0; r < E.count; ++r)
                if (!std::getline(f, line)) { err = "unexpected EOF skipping '" + E.name + "'"; return false; }
        } else {
            size_t row = 0;
            for (const Prop& p : E.props) {
                if (p.type == "list") { err = "cannot skip list element '" + E.name + "' before vertex"; return false; }
                row += p.size;
            }
            f.seekg((std::streamoff)(row * E.count), std::ios::cur);
        }
    }

    // ---- read vertices ----
    out.x.resize(V.count); out.y.resize(V.count); out.z.resize(V.count);
    if (ik >= 0) out.k.resize(V.count); else out.k.clear();

    if (ascii) {
        std::vector<double> vals(V.props.size());
        for (size_t r = 0; r < V.count; ++r) {
            for (size_t j = 0; j < vals.size(); ++j) {
                if (!(f >> vals[j])) {
                    err = "unexpected end of data at vertex " + std::to_string(r) +
                          " (header says " + std::to_string(V.count) + ")";
                    return false;
                }
            }
            out.x[r] = (float)vals[ix]; out.y[r] = (float)vals[iy]; out.z[r] = (float)vals[iz];
            if (ik >= 0) out.k[r] = (float)vals[ik];
        }
    } else {
        std::vector<size_t> offs(V.props.size());
        size_t row = 0;
        for (size_t j = 0; j < V.props.size(); ++j) { offs[j] = row; row += V.props[j].size; }
        std::vector<char> buf(row);
        for (size_t r = 0; r < V.count; ++r) {
            if (!f.read(buf.data(), (std::streamsize)row)) {
                err = "unexpected end of binary data at vertex " + std::to_string(r);
                return false;
            }
            out.x[r] = (float)read_scalar(&buf[offs[ix]], V.props[ix].type);
            out.y[r] = (float)read_scalar(&buf[offs[iy]], V.props[iy].type);
            out.z[r] = (float)read_scalar(&buf[offs[iz]], V.props[iz].type);
            if (ik >= 0) out.k[r] = (float)read_scalar(&buf[offs[ik]], V.props[ik].type);
        }
    }
    return true;
}
