#include "parts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "chess_movegen.hpp"

namespace gpu_perft {

namespace {

// Limits for the estimated positions of a part, at the division and one ply
// above. Plans leave out captures. Real numbers are up to twice as large at the
// depths that matter, which then fills the tables of a 24 GB device, and far
// larger for parts that miss a piece.
constexpr double kMaxDivided = 60e6;
constexpr double kMaxAbove = 120e6;

std::uint64_t mix(std::uint64_t h) {
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

struct WeightedKey {
  SideKey key;
  double weight;
  double by_moves = 0; // the part of the weight without captures
};

// What one side can reach by moving alone, without captures. Positions that
// both sides reach are close to all pairs of these.
struct SoloMoves {
  std::vector<std::vector<WeightedKey>> keys; // by number of moves
  std::vector<double> total;
  // Pairs of keys before and after the last move
  std::vector<std::pair<SideKey, SideKey>> steps;
  // After all moves, seen by the side as White. A sample has a higher weight.
  std::vector<Board> boards;
  double weight = 1;

  // Only the bits of the keys in `known` are set.
  SoloMoves(Board board, Color side, int moves, SideKey known)
      : known(known) {
    // Let the side play as White.
    if (side == Black)
      board = Position::pack(board, 0).reverse().unpack();
    boards = {prepared(board)};
    for (int made = 0;; ++made) {
      count();
      if (made == moves)
        return;
      advance(made + 1 == moves);
    }
  }

  // How often each square holds a piece, as seen by the other side.
  std::array<double, 64> occupancy() const {
    std::array<double, 64> result{};
    for (const Board &board : boards)
      for (Bitboard own = board.occupied[White]; own;)
        result[pop_first(own) ^ 56] += 1.0 / double(boards.size());
    return result;
  }

  // Replaces the last weights by some that include captures. `others` is the
  // occupancy of the other side.
  //
  // A piece can only have been captured where the other side has been. Take the
  // share of its placements that are still there for the chance of that. This
  // gives nearly the right number of positions in total, and the right size
  // for keys that miss a piece.
  void add_captures(const std::array<double, 64> &others) {
    // Fits the known numbers of distinct positions after 10 and 11 plies.
    constexpr double scale = 1.3;
    constexpr unsigned pairs = 16; // one in so many boards also loses two
    std::unordered_map<SideKey, double> found;
    std::size_t index = 0;
    for (const Board &board : boards) {
      const Bitboard own = board.occupied[White];
      const Bitboard pawns = board.pieces[White][Pawn];
      const auto add = [&](Bitboard lost, double chance) {
        found[side_key(own & ~lost, pawns & ~lost) & known] += weight * chance;
      };
      // Our pieces may have taken others where they stand.
      double taken = 1;
      for (Bitboard rest = own; rest;)
        taken += scale * others[pop_first(rest)];
      add(0, taken);
      const bool both = index++ % pairs == 0;
      for (Bitboard rest = own & ~board.pieces[White][King]; rest;) {
        const int first = pop_first(rest);
        const double chance = scale * others[first];
        if (chance == 0)
          continue;
        add(bit(first), chance * taken);
        if (both)
          for (Bitboard more = rest; more;) {
            const int second = pop_first(more);
            const double again = scale * others[second];
            if (again > 0)
              add(bit(first) | bit(second), pairs * chance * again * taken);
          }
      }
    }
    auto all = sorted(found);
    auto known_key = keys.back().begin();
    for (WeightedKey &k : all)
      if (known_key != keys.back().end() && known_key->key == k.key)
        k.by_moves = (known_key++)->weight;
    keys.back() = std::move(all);
  }

private:
  SideKey known;

  static Board prepared(Board board) {
    board.side_to_move = White;
    board.ep_square = kNoSquare;
    return board;
  }

  SideKey key_of(const Board &board) const {
    return side_key(board.occupied[White], board.pieces[White][Pawn]) & known;
  }

  static std::vector<WeightedKey>
  sorted(const std::unordered_map<SideKey, double> &found) {
    std::vector<WeightedKey> result;
    result.reserve(found.size());
    for (const auto &[key, sum] : found)
      result.push_back({key, sum, sum});
    std::sort(result.begin(), result.end(),
              [](const auto &a, const auto &b) { return a.key < b.key; });
    return result;
  }

  void count() {
    std::unordered_map<SideKey, double> found;
    for (const Board &board : boards)
      found[key_of(board)] += weight;
    keys.push_back(sorted(found));
    total.push_back(double(boards.size()) * weight);
  }

  static std::uint64_t hash(const Position &p) {
    std::uint64_t h = 0;
    for (const std::uint64_t word : {p.a, p.b, p.c, p.white})
      h = mix(h ^ word) + 0x9e3779b97f4a7c15ULL;
    return mix(h ^ p.state);
  }

  // Replaces the boards by their distinct children, or by a sample of them
  // after the last move. Children are selected by hash, so that all moves to
  // the same child agree. A sample of parents would count children with several
  // parents more than once. That also rules out sampling before another move.
  // Steps between keys stay complete, since the planner divides badly without.
  void advance(bool last) {
    constexpr std::size_t enough = 250'000;
    const auto order = [](const Position &p) {
      return std::tie(p.a, p.b, p.c, p.white, p.state);
    };
    const std::uint64_t step = last ? (boards.size() + enough - 1) / enough : 1;
    weight = double(step);
    std::vector<Position> next;
    steps.clear();
    for (const Board &board : boards) {
      Move moves[kMaxMoves];
      const int n = generate_legal_moves(board, moves);
      for (int i = 0; i < n; ++i) {
        if (board.occupied[Black] & bit(moves[i].to()))
          continue;
        const Board child = prepared(make_move(board, moves[i]));
        steps.emplace_back(key_of(board), key_of(child));
        const Position packed = Position::pack(child, 0);
        if (step == 1 || hash(packed) % step == 0)
          next.push_back(packed);
      }
    }
    std::sort(next.begin(), next.end(), [&](const auto &a, const auto &b) {
      return order(a) < order(b);
    });
    next.erase(std::unique(next.begin(), next.end(),
                           [](const auto &a, const auto &b) {
                             return a.same_board(b);
                           }),
               next.end());
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    boards.clear();
    for (const Position &p : next)
      boards.push_back(p.unpack());
  }
};

// A key one move earlier and the known keys that may follow it.
struct Parent {
  double weight;
  std::vector<SideKey> next;
};

struct Node {
  KeyCube cube;
  std::vector<WeightedKey> keys;
  std::vector<unsigned> parents;
};

} // namespace

// Divides sets of keys, based on what both sides can reach.
class Planner {
public:
  // Only the bits of the keys in `known` are used.
  Planner(const Board &board, int plies, SideKey known, bool captures) {
    const Color side =
        plies % 2 ? board.side_to_move : opposite(board.side_to_move);
    const int own = (plies + 1) / 2;
    SoloMoves mover(board, side, own, known);
    const SoloMoves other(board, opposite(side), plies - own, known);
    const double others = other.total.back();
    if (captures)
      mover.add_captures(other.occupancy());
    auto step = mover.steps.begin();
    for (const auto &k : mover.keys[own - 1]) {
      Parent parent{k.weight * others, {}};
      for (; step != mover.steps.end() && step->first <= k.key; ++step)
        if (step->first == k.key)
          parent.next.push_back(step->second);
      parents.push_back(std::move(parent));
    }
    for (const auto &k : mover.keys[own])
      all.keys.push_back({k.key, k.weight * others, k.by_moves * others});
    for (unsigned i = 0; i < parents.size(); ++i)
      all.parents.push_back(i);
  }

  const Node &everything() const { return all; }

  // The estimated positions at the division and one ply above.
  std::pair<double, double> sizes(const Node &node) const {
    double divided = 0, above = 0;
    for (const auto &k : node.keys)
      divided += k.weight;
    for (const unsigned i : node.parents)
      above += parents[i].weight;
    return {divided, above};
  }

  // The keys of a node that are also in the cube.
  Node select(const Node &node, const KeyCube &cube) const {
    Node part;
    part.cube = cube;
    for (const auto &k : node.keys)
      if (cube.contains(k.key))
        part.keys.push_back(k);
    for (const unsigned i : node.parents)
      if (std::any_of(parents[i].next.begin(), parents[i].next.end(),
                      [&](SideKey k) { return cube.contains(k); }))
        part.parents.push_back(i);
    return part;
  }

  // Both halves of a node, or nothing if it is a single key.
  std::vector<Node> halves(const Node &node) const {
    // The parents of keys that need a capture are not known. Such keys favour
    // bits that repeat much, so they only count if the others are alike.
    int best = best_bit(node, &WeightedKey::by_moves);
    if (best < 0)
      best = best_bit(node, &WeightedKey::weight);
    std::vector<Node> result;
    if (best >= 0) // otherwise a single key
      for (const SideKey value : {0, 1})
        result.push_back(
            select(node, {node.cube.mask | SideKey(1) << best,
                          node.cube.value | value << best, 0}));
    return result;
  }

private:
  // The bit that divides the weights evenly and needs few parents twice, or -1.
  int best_bit(const Node &node, double WeightedKey::*weight) const {
    double divided = 0;
    double ones[kSideKeyBits]{};
    for (const auto &k : node.keys) {
      if (k.*weight == 0)
        continue;
      divided += k.*weight;
      for (SideKey bits = k.key; bits; bits &= bits - 1)
        ones[__builtin_ctzll(bits)] += k.*weight;
    }
    if (divided == 0)
      return -1;

    // Parents that would be needed on both sides of each bit.
    double both[kSideKeyBits]{};
    for (const unsigned i : node.parents) {
      SideKey one = 0, zero = 0;
      for (const SideKey next : parents[i].next)
        if (node.cube.contains(next)) {
          one |= next;
          zero |= ~next;
        }
      for (SideKey bits = one & zero; bits; bits &= bits - 1)
        both[__builtin_ctzll(bits)] += parents[i].weight;
    }
    const double above = sizes(node).second;
    int best = -1;
    double best_cost = 0;
    for (int b = 0; b < kSideKeyBits; ++b) {
      const double share = ones[b] / divided;
      if (node.cube.mask >> b & 1 || !(share > 1e-9 && share < 1 - 1e-9))
        continue;
      const double evenness =
          -share * std::log(share) - (1 - share) * std::log(1 - share);
      const double repeated = above > 0 ? both[b] / above : 0;
      const double cost = (repeated + 1e-3) / evenness;
      if (best < 0 || cost < best_cost) {
        best = b;
        best_cost = cost;
      }
    }
    return best;
  }

  std::vector<Parent> parents;
  Node all;
};

std::vector<KeyCube> plan_parts(const Board &board, int depth, bool wide) {
  const int plies = depth - kPlanDepth;
  if (plies < 1)
    return {KeyCube{}};
  // The older plan must never change, or its finished parts become invalid.
  const bool narrow = depth <= 16 && !wide;
  const Planner planner(board, plies, narrow ? kNearKey : ~SideKey(0), false);
  const int max_bits = narrow ? 28 : kSideKeyBits;
  std::vector<Node> open{planner.everything()};
  std::vector<KeyCube> done;
  while (!open.empty()) {
    Node node = std::move(open.back());
    open.pop_back();
    const auto [divided, above] = planner.sizes(node);
    std::vector<Node> halves;
    if ((divided > kMaxDivided || above > kMaxAbove) &&
        __builtin_popcountll(node.cube.mask) < max_bits)
      halves = planner.halves(node);
    if (halves.empty()) {
      node.cube.size = divided;
      done.push_back(node.cube);
    }
    for (Node &half : halves)
      open.push_back(std::move(half));
  }

  // Neighbours are alike. A random order gives useful estimates of the time
  // left from the start.
  std::sort(done.begin(), done.end(), [](const KeyCube &a, const KeyCube &b) {
    const auto place = [](const KeyCube &c) {
      return std::pair(mix(mix(c.mask) ^ c.value), c.value);
    };
    return place(a) < place(b);
  });
  return done;
}

PartSplitter::PartSplitter(const Board &board, int depth) {
  if (depth > kPlanDepth)
    planner =
        std::make_unique<Planner>(board, depth - kPlanDepth, ~SideKey(0), true);
}

PartSplitter::~PartSplitter() = default;

std::vector<KeyCube> PartSplitter::split(const KeyCube &part, bool above,
                                         double fraction) const {
  if (!planner)
    return {};
  const auto size = [&](const Node &node) {
    const auto [divided, parents] = planner->sizes(node);
    return above ? parents : divided;
  };
  std::vector<Node> open{planner->select(planner->everything(), part)};
  const double limit = fraction * size(open.front());
  std::vector<KeyCube> result;
  while (!open.empty()) {
    const Node node = std::move(open.back());
    open.pop_back();
    const bool whole = node.cube.mask == part.mask;
    auto halves = whole || size(node) > limit ? planner->halves(node)
                                              : std::vector<Node>{};
    if (halves.empty() && !whole)
      result.push_back(node.cube);
    for (Node &half : halves)
      open.push_back(std::move(half));
  }
  return result;
}

std::uint64_t plan_fingerprint(const std::vector<KeyCube> &parts) {
  std::uint64_t hash = parts.size();
  for (const KeyCube &part : parts)
    hash = mix(mix(hash ^ part.mask) ^ part.value) + 0x9e3779b97f4a7c15ULL;
  return hash;
}

} // namespace gpu_perft
