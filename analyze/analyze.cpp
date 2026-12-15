// =============================================================================
// analyze.cpp: observables from bit-packed Ising snapshot files
//
// Reads binary spin snapshots produced by the simulation (one file per
// temperature index and run), computes an observable for every snapshot, and
// writes the result as a CSV with one column per temperature.
//
// Observables (-op):
//   magnetization  Mean spin per site, m = (1/N) * sum_i s_i
//   energyNN       Nearest-neighbour Ising energy (total, not per spin) on a
//                  quadratic, triangular, honeycomb or cubic lattice
//   energyLRIM     Long-range Ising energy per spin with kernel
//                  K(r) ~ r^-(2+sigma), evaluated by FFT (FFTW) on a 2D
//                  periodic lattice
//
// Input layout:
//   <dir-path>/temp_<t>/Snapshots_<r>.dat   t = 0..num_temps-1, r = 0..num_runs-1
//   Each file: repeated [uint64 num_words][num_words x uint64 bit-packed spins]
//   (bit = 1 -> +1, bit = 0 -> -1)
//   <temp-path>: text file, one header line, then rows whose 2nd column is the
//   temperature for that temp_<t> directory.
//
// Output CSV (--save-path):
//   header "temp,T_0,T_1,..."; rows "snapshot_<k>,v_0,v_1,..."
//   Snapshots from all runs are concatenated per temperature.
//   All temperatures must have the same number of snapshots.
//
// Compile:
//   g++ -O3 -march=native -std=c++17 analyze.cpp -o analyze -lfftw3
//
// Usage:
//   ./analyze -op <magnetization|energyNN|energyLRIM> -N <num_spins> -L <L>
//             -t <num_temps> -r <num_runs> --dir-path <dir> --temp-path <file>
//             --save-path <out.csv> [-ltype <lattice>] [-J <coupling>]
//             [--sigma <sigma>]
//
// Examples:
//   # Magnetization, 64x64 lattice, 40 temperatures, 10 runs each
//   ./analyze -op magnetization -N 4096 -L 64 -t 40 -r 10 \
//             --dir-path data/L64 --temp-path data/L64/temps.txt \
//             --save-path out/mag_L64.csv
//
//   # Nearest-neighbour energy, triangular lattice, J = 1
//   ./analyze -op energyNN -ltype triangular -J 1.0 -N 4096 -L 64 -t 40 -r 10 \
//             --dir-path data/L64 --temp-path data/L64/temps.txt \
//             --save-path out/energy_L64.csv
//
//   # Long-range energy with sigma = 1.5
//   ./analyze -op energyLRIM --sigma 1.5 -N 4096 -L 64 -t 40 -r 10 \
//             --dir-path data/L64 --temp-path data/L64/temps.txt \
//             --save-path out/energyLRIM_L64.csv
//
//   # Print the spins and magnetization of every snapshot in one file
//   ./analyze -N 4096 --print-snapshot data/L64/temp_0/Snapshots_0.dat
// =============================================================================


#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <fftw3.h>

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double ReLu(double x) {
    return std::max(0.0, x);
}

// ---------------------------------------------------------------------------
// SnapshotReader
//
// File format:
//   [uint64_t num_words][num_words * uint64_t bit-packed spin words]...
// repeated until EOF.
// ---------------------------------------------------------------------------
class SnapshotReader {
public:
    SnapshotReader(const std::string& filepath, int num_spins)
        : file_(filepath, std::ios::binary),
          num_spins_(num_spins),
          expected_words_((num_spins + 63) / 64) {
        if (!file_.is_open()) {
            throw std::runtime_error("Failed to open file: " + filepath);
        }
    }

    int num_spins() const { return num_spins_; }
    int snapshot_index() const { return snapshot_index_; }

    std::optional<std::vector<uint64_t>> next() {
        while (true) {
            uint64_t num_words = 0;
            file_.read(reinterpret_cast<char*>(&num_words), sizeof(num_words));

            if (file_.eof()) {
                return std::nullopt;
            }
            if (!file_ || file_.gcount() < static_cast<std::streamsize>(sizeof(num_words))) {
                throw std::runtime_error("Truncated header at snapshot " + std::to_string(snapshot_index_));
            }

            if (num_words != expected_words_) {
                std::cerr << "  Warning: expected " << expected_words_ << " words for a "
                          << num_spins_ << " spin lattice, got "
                          << num_words << ". Skipping unpack.\n";
                file_.seekg(static_cast<std::streamoff>(num_words * sizeof(uint64_t)), std::ios::cur);
                ++snapshot_index_;
                continue;
            }

            std::vector<uint64_t> state(num_words);
            file_.read(reinterpret_cast<char*>(state.data()),
                       static_cast<std::streamsize>(num_words * sizeof(uint64_t)));
            if (!file_) {
                throw std::runtime_error("Truncated snapshot data at index " + std::to_string(snapshot_index_));
            }

            ++snapshot_index_;
            return state;
        }
    }

private:
    std::ifstream file_;
    int num_spins_;
    uint64_t expected_words_;
    int snapshot_index_ = 0;
};


// ---------------------------------------------------------------------------
// Bit-unpacking helpers
// ---------------------------------------------------------------------------

std::vector<int> unpack_spins(const std::vector<uint64_t>& state, int num_spins) {
    std::vector<int> spins(num_spins);
    for (int spin_idx = 0; spin_idx < num_spins; ++spin_idx) {
        int word_idx = spin_idx / 64;
        int bit_idx  = spin_idx % 64;
        int bit = static_cast<int>((state[word_idx] >> bit_idx) & 1ULL);
        spins[spin_idx] = bit ? 1 : -1;
    }
    return spins;
}

// ---------------------------------------------------------------------------
// Lattice neighbors
// ---------------------------------------------------------------------------

std::vector<int> neighbors_square(int L) {
    int N = L * L;
    std::vector<int> neigh(N * 4);

    for (int i = 0; i < L; i++) {
        for (int j = 0; j < L; j++) {
            int id = i * L + j;
            neigh[id * 4 + 0] = ((i - 1 + L) % L) * L + j;      // up
            neigh[id * 4 + 1] = ((i + 1) % L) * L + j;          // down
            neigh[id * 4 + 2] = i * L + ((j - 1 + L) % L);      // left
            neigh[id * 4 + 3] = i * L + ((j + 1) % L);          // right
        }
    }
    return neigh;
}

std::vector<int> neighbors_triangular(int Lx, int Ly) {
    if (Lx <= 0 || Ly <= 0) {
        throw std::invalid_argument("Lattice dimensions must be positive.");
    }

    if (Lx % 2 != 0) {
        throw std::invalid_argument("Lattice width (Lx) must be even for triangular lattice.");
    }

    if (Ly % 2 != 0) {
        throw std::invalid_argument("Lattice height (Ly) must be even for triangular lattice.");
    }

    int N = Lx * Ly;
    std::vector<int> neigh(N * 6);

    for (int i = 0; i < Ly; i++) {
        for (int j = 0; j < Lx; j++) {

            int id = i * Lx + j;

            int im = (i - 1 + Ly) % Ly;
            int ip = (i + 1) % Ly;
            int jm = (j - 1 + Lx) % Lx;
            int jp = (j + 1) % Lx;

            if (i % 2 == 0) {

                neigh[id * 6 + 0] = im * Lx + jm;
                neigh[id * 6 + 1] = im * Lx + j;
                neigh[id * 6 + 2] = i  * Lx + jm;
                neigh[id * 6 + 3] = i  * Lx + jp;
                neigh[id * 6 + 4] = ip * Lx + jm;
                neigh[id * 6 + 5] = ip * Lx + j;

            } else {

                neigh[id * 6 + 0] = im * Lx + j;
                neigh[id * 6 + 1] = im * Lx + jp;
                neigh[id * 6 + 2] = i  * Lx + jm;
                neigh[id * 6 + 3] = i  * Lx + jp;
                neigh[id * 6 + 4] = ip * Lx + j;
                neigh[id * 6 + 5] = ip * Lx + jp;
            }
        }
    }

    return neigh;
}

std::vector<int> neighbors_honeycomb(int Lx, int Ly) {
    if (Lx <= 0 || Ly <= 0) {
        throw std::invalid_argument("Lattice dimensions must be positive.");
    }

    if (Lx % 2 != 0) {
        throw std::invalid_argument("Lattice width (Lx) must be even for honeycomb lattice.");
    }

    if (Ly % 2 != 0) {
        throw std::invalid_argument("Lattice height (Ly) must be even for honeycomb lattice.");
    }

    int N = Lx * Ly;
    std::vector<int> neigh(N * 3);

    for (int i = 0; i < Ly; i++) {
        for (int j = 0; j < Lx; j++) {

            int id = i * Lx + j;

            int im = (i - 1 + Ly) % Ly;
            int ip = (i + 1) % Ly;
            int jm = (j - 1 + Lx) % Lx;
            int jp = (j + 1) % Lx;

            if ((i + j) % 2 == 0) {
                neigh[id * 3 + 0] = im * Lx + j; // up
                neigh[id * 3 + 1] = i * Lx + jp; // right
                neigh[id * 3 + 2] = ip * Lx + j; // down
            } else {
                neigh[id * 3 + 0] = im * Lx + j; // up
                neigh[id * 3 + 1] = i * Lx + jm; // left
                neigh[id * 3 + 2] = ip * Lx + j; // down
            }
        }
    }

    return neigh;
}

std::vector<int> neighbors_cubic(int L) {
    int N = L * L * L;
    std::vector<int> neigh(N * 6);

    for (int i = 0; i < L; i++) {
        for (int j = 0; j < L; j++) {
            for (int k = 0; k < L; k++) {
                int id = i * L * L + j * L + k;
                neigh[id * 6 + 0] = ((i - 1 + L) % L) * L * L + j * L + k; // -i
                neigh[id * 6 + 1] = ((i + 1) % L) * L * L + j * L + k;     // +i
                neigh[id * 6 + 2] = i * L * L + ((j - 1 + L) % L) * L + k; // -j
                neigh[id * 6 + 3] = i * L * L + ((j + 1) % L) * L + k;     // +j
                neigh[id * 6 + 4] = i * L * L + j * L + ((k - 1 + L) % L); // -k
                neigh[id * 6 + 5] = i * L * L + j * L + ((k + 1) % L);     // +k
            }
        }
    }
    return neigh;
}

// ---------------------------------------------------------------------------
// Magnetization and energy calculations
// ---------------------------------------------------------------------------

double magnetization(const std::vector<int>& spins) {
    double sum = 0.0;
    for (int s : spins) sum += s;
    return sum / static_cast<double>(spins.size());
}

struct LatticeNN {
    int dim; 
    int z; 
    std::vector<int> neighbors;
};

LatticeNN makeNN(const std::string& lattice_type, int L) {
    if (lattice_type == "square") {
        return {2, 4, neighbors_square(L)};
    } else if (lattice_type == "triangular") {
        return {2, 6, neighbors_triangular(L, L)};
    } else if (lattice_type == "honeycomb") {
        return {2, 3, neighbors_honeycomb(L, L)};
    } else if (lattice_type == "cubic") {
        return {3, 6, neighbors_cubic(L)};
    } else {
        throw std::invalid_argument("Unsupported lattice type: " + lattice_type);
    }
}

class EnergyNN {
    public: 
        EnergyNN(const LatticeNN& lattice, double J) : lattice_(lattice), J_(J) {}
        double energy(const std::vector<int>& spins) const {
            long long acc = 0;
            const int z = lattice_.z;
            const int N = static_cast<int>(spins.size());
            for (int i = 0; i < N; ++i)
                for (int n = 0; n < z; ++n)
                    acc += spins[i] * spins[lattice_.neighbors[i * z + n]];
            return -0.5 * J_ * static_cast<double>(acc) / N;   // each bond seen twice
        }
    private:
        const LatticeNN& lattice_;
        double J_;
};

struct EnergyLRIM {
    int L, N, Nk;
    std::vector<double> Khat;            // FFT of kernel, size L*(L/2+1)
    double* real_buf;                    // L*L
    fftw_complex* cplx_buf;              // L*(L/2+1)
    fftw_plan fwd, inv;

    EnergyLRIM(int L_, double sigma) : L(L_), N(L_*L_), Nk(L_*(L_/2 + 1)) {
        real_buf = fftw_alloc_real(N);
        cplx_buf = fftw_alloc_complex(Nk);
        fwd = fftw_plan_dft_r2c_2d(L, L, real_buf, cplx_buf, FFTW_MEASURE);
        inv = fftw_plan_dft_c2r_2d(L, L, cplx_buf, real_buf, FFTW_MEASURE);

        // Kernel indexed by displacement mod L, same box [-L/2, L/2) and
        // normalisation (sum = 4) as your LongRange_DistancePrecompute.
        std::vector<double> K(N, 0.0);
        double sum = 0.0;
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                if (x == 0 && y == 0) continue;
                int dx = (x >= L/2) ? x - L : x;
                int dy = (y >= L/2) ? y - L : y;
                double v = std::pow(double(dx*dx + dy*dy), -(2.0 + sigma) / 2.0);
                K[y*L + x] = v;
                sum += v;
            }
        for (double& v : K) v *= 4.0 / sum;

        for (int i = 0; i < N; ++i) real_buf[i] = K[i];
        fftw_execute(fwd);
        Khat.resize(Nk);
        for (int q = 0; q < Nk; ++q) Khat[q] = cplx_buf[q][0];  // real, since K is symmetric
    }

    ~EnergyLRIM() {
        fftw_destroy_plan(fwd); fftw_destroy_plan(inv);
        fftw_free(real_buf);    fftw_free(cplx_buf);
    }

    double energy(const std::vector<int>& s) {
        for (int i = 0; i < N; ++i) real_buf[i] = s[i];
        fftw_execute(fwd);                                   // s -> s_hat
        for (int q = 0; q < Nk; ++q) {                       // h_hat = K_hat * s_hat
            cplx_buf[q][0] *= Khat[q];
            cplx_buf[q][1] *= Khat[q];
        }
        fftw_execute(inv);                                   // h (unnormalised: times N)
        double acc = 0.0;
        for (int i = 0; i < N; ++i) acc += s[i] * real_buf[i];
        return -0.5 * acc / N;                               // 1/N: FFTW normalisation, 1/2: each pair once
    }
};

// ---------------------------------------------------------------------------
// Reader-based observables
// ---------------------------------------------------------------------------

void print_lattice_snapshots(const std::string& filepath, int num_spins) {
    SnapshotReader reader(filepath, num_spins);

    while (auto state = reader.next()) {
        std::cout << "=== Snapshot " << (reader.snapshot_index() - 1) << " ===\n";
        std::cout << "Header: num_words = " << state->size() << "\n";

        auto spins = unpack_spins(*state, num_spins);
        for (int s : spins) {
            std::cout << (s == 1 ? " +1" : " -1");
        }
        std::cout << "\n";

        std::cout << "Magnetization: " << magnetization(spins) << "\n";
    }

    std::cout << "Total snapshots read: " << reader.snapshot_index() << "\n";
}

std::vector<double> return_mag(const std::string& filepath, int num_spins) {
    SnapshotReader reader(filepath, num_spins);
    std::vector<double> m;

    while (auto state = reader.next()) {
        auto spins = unpack_spins(*state, num_spins);
        m.push_back(magnetization(spins));
    }
    return m;
}

std::vector<double> return_energyNN(const std::string& filepath, int num_spins, std::string lattice_type, double J=1.0) {
    SnapshotReader reader(filepath, num_spins);
    int L = static_cast<int>(std::sqrt(num_spins));
    LatticeNN lattice = makeNN(lattice_type, L);
    EnergyNN analyzer(lattice, J);
    std::vector<double> e;

    while (auto state = reader.next()) {
        auto spins = unpack_spins(*state, num_spins);
        e.push_back(analyzer.energy(spins));
    }
    return e;
}

std::vector<double> return_energyLRIM(const std::string& filepath, int num_spins, double sigma) {
    SnapshotReader reader(filepath, num_spins);
    int L = static_cast<int>(std::sqrt(num_spins));
    EnergyLRIM analyzer(L, sigma);
    std::vector<double> e;

    while (auto state = reader.next()) {
        auto spins = unpack_spins(*state, num_spins);
        e.push_back(analyzer.energy(spins));
    }
    return e;
}

std::vector<double> read_temperatures(const std::string& temp_file) {
    std::ifstream f(temp_file);
    if (!f.is_open()) {
        throw std::runtime_error("Could not open file: " + temp_file);
    }

    std::vector<double> temps;
    std::string line;

    // Skip header
    std::getline(f, line);

    while (std::getline(f, line)) {
        std::istringstream iss(line);
        std::string first, second;
        if (iss >> first >> second) {
            temps.push_back(std::stod(second));
        }
    }
    f.close();

    return temps;
}

// ---------------------------------------------------------------------------
// CSV export (ported from the Python script)
// ---------------------------------------------------------------------------

struct Args {
    std::string order_parameter;
    std::string lattice_type;
    double J = 1.0;
    int N;
    int L;
    int num_temps = 0;
    int num_runs = 0;
    double sigma = 0.0;
    std::string dir_path;
    std::string temp_path;
    std::string save_path;
};

// Writes columns temp_0..temp_{n-1}, rows snapshot_0..snapshot_{m-1},
// matching pandas' to_csv(index=True) layout.
void write_csv(const std::string& save_path, const std::vector<std::vector<double>>& columns, const std::vector<double>& temperatures) {
    const size_t rows = columns.empty() ? 0 : columns[0].size();
    for (size_t t = 0; t < columns.size(); ++t) {
        if (columns[t].size() != rows) {
            throw std::runtime_error("Column temp_" + std::to_string(t) + " has " +
                                     std::to_string(columns[t].size()) + " rows, expected " +
                                     std::to_string(rows) + " (all temperatures need equal snapshot counts)");
        }
    }

    std::filesystem::path p(save_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());

    std::ofstream out(save_path);
    if (!out.is_open()) throw std::runtime_error("Failed to open for writing: " + save_path);
    out << std::setprecision(std::numeric_limits<double>::max_digits10);

    out << "temp";
    for (size_t t = 0; t < columns.size(); ++t) out << "," << temperatures[t];
    out << "\n";
    for (size_t r = 0; r < rows; ++r) {
        out << "snapshot_" << r;
        for (size_t t = 0; t < columns.size(); ++t) out << "," << columns[t][r];
        out << "\n";
    }
}

template <typename Observable>
void save_observable(const Args& args, Observable&& obs) {
    std::vector<std::vector<double>> columns(args.num_temps);
    const auto temperatures = read_temperatures(args.temp_path);
    for (int temp = 0; temp < args.num_temps; ++temp) {
        for (int run = 0; run < args.num_runs; ++run) {
            const std::string filename = args.dir_path + "/temp_" + std::to_string(temp) +
                                         "/Snapshots_" + std::to_string(run) + ".dat";
            std::vector<double> v = obs(filename);
            columns[temp].insert(columns[temp].end(), v.begin(), v.end());
        }
    }
    write_csv(args.save_path, columns, temperatures);
}

void save_magnetization(const Args& args) {
    save_observable(args, [&](const std::string& f) {
        return return_mag(f, args.N);
    });
}

void save_energyNN(const Args& args) {
    save_observable(args, [&](const std::string& f) {
        return return_energyNN(f, args.N, args.lattice_type, args.J);
    });
}

void save_energyLRIM(const Args& args) {
    save_observable(args, [&](const std::string& f) {
        return return_energyLRIM(f, args.N, args.sigma);
    });
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

static void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " -op <magnetization|energyLRIM> -N <size> -t <num_temps> -r <num_runs>\n"
        << "         [-ltype <lattice_type>] [-J <coupling>] [-sigma <sigma_value>] [--dir-path <dir>] [--temp-path <temp>] [--save-path <save>] [-ltype <lattice_type>]\n";
}

static bool is_flag(const std::string& s) {
    // A flag starts with '-' followed by a non-digit/non-dot (so negatives are values).
    return s.size() > 1 && s[0] == '-' && !(std::isdigit(static_cast<unsigned char>(s[1])) || s[1] == '.');
}

Args parse_args(int argc, char** argv) {
    Args args;
    auto need_value = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + argv[i]);
        return argv[++i];
    };
    auto int_list = [&](int& i) {
        std::vector<int> v;
        while (i + 1 < argc && !is_flag(argv[i + 1])) v.push_back(std::stoi(argv[++i]));
        if (v.empty()) throw std::invalid_argument(std::string("Missing values for ") + argv[i]);
        return v;
    };

    bool have_op = false, have_N = false, have_t = false, have_r = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-op" || a == "--order-parameter") { args.order_parameter = need_value(i); have_op = true; }
        else if (a == "-ltype" || a == "--lattice-type") { args.lattice_type = need_value(i); }
        else if (a == "-J" || a == "--coupling") { args.J = std::stod(need_value(i)); }
        else if (a == "-N" || a == "--num-spins") { args.N = std::stoi(need_value(i)); have_N = true; }
        else if (a == "-t" || a == "--num-temps") { args.num_temps = std::stoi(need_value(i)); have_t = true; }
        else if (a == "-r" || a == "--num-runs") { args.num_runs = std::stoi(need_value(i)); have_r = true; }
        else if (a == "--sigma") { args.sigma = std::stod(need_value(i)); }
        else if (a == "--dir-path") { args.dir_path = need_value(i); }
        else if (a == "--temp-path") { args.temp_path = need_value(i); }
        else if (a == "--save-path") { args.save_path = need_value(i); }
        else if (a == "--print-snapshot") { print_lattice_snapshots(need_value(i), args.N); return args; }
        else throw std::invalid_argument("Unknown argument: " + a);
    }
    if (!(have_op && have_N && have_t && have_r)) {
        throw std::invalid_argument("Missing required argument(s)");
    }
    return args;
}

static bool contains(const std::string& s, const char* sub) {
    return s.find(sub) != std::string::npos;
}

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        print_usage(argv[0]);
        return 2;
    }

    try {
        if (args.order_parameter == "energyLRIM") {
            if (args.sigma <= 0) {
                throw std::invalid_argument("energyLRIM needs sigma > 0, but got sigma=" + std::to_string(args.sigma));
            }
            save_energyLRIM(args);
        } else if (args.order_parameter == "energyNN") {
            save_energyNN(args);
        } else if (args.order_parameter == "magnetization") {
            save_magnetization(args);
        } else {
            throw std::invalid_argument("Unknown order parameter: " + args.order_parameter);
        }

        std::cout << "Saved average " << args.order_parameter
                    << " to " << args.save_path << "\n";
    
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}