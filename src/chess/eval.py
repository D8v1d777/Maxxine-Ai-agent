"""
Evaluation function for the chess engine.

Combines material, piece-square tables, mobility, king safety, and pawn
structure into a single score from the side-to-move's perspective (positive
means side to move is ahead).
"""

from __future__ import annotations

from typing import Optional

from .board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, opp, file_of, rank_of, square


# ---------------------------------------------------------------------------
# Material values (centipawns)
# ---------------------------------------------------------------------------

MATERIAL = {
    PAWN: 100,
    KNIGHT: 320,
    BISHOP: 330,
    ROOK: 500,
    QUEEN: 900,
    KING: 0,
}

# ---------------------------------------------------------------------------
# Piece-square tables (centipawns), indexed by square (a1=0).
# White tables are written from white's perspective; black's table is the
# mirror (rank flipped).
# ---------------------------------------------------------------------------

PAWN_PST = [
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0,   0,   0,  20,  20,   0,   0,   0,
     5,  -5, -10,   0,   0, -10,  -5,   5,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_PST = [
   -50, -40, -30, -30, -30, -30, -40, -50,
   -40, -20,   0,   0,   0,   0, -20, -40,
   -30,   0,  10,  15,  15,  10,   0, -30,
   -30,   5,  15,  20,  20,  15,   5, -30,
   -30,   0,  15,  20,  20,  15,   0, -30,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -40, -20,   0,   5,   5,   0, -20, -40,
   -50, -40, -30, -30, -30, -30, -40, -50,
]

BISHOP_PST = [
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -20, -10, -10, -10, -10, -10, -10, -20,
]

ROOK_PST = [
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,
]

QUEEN_PST = [
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
    -5,   0,   5,   5,   5,   5,   0,  -5,
     0,   0,   5,   5,   5,   5,   0,  -5,
   -10,   5,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20,
]

KING_PST_MID = [
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -20, -30, -30, -40, -40, -30, -30, -20,
   -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20,   0,   0,   0,   0,  20,  20,
    20,  30,  10,   0,   0,  10,  30,  20,
]

KING_PST_END = [
   -50, -40, -30, -20, -20, -30, -40, -50,
   -30, -20, -10,   0,   0, -10, -20, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -30,   0,   0,   0,   0, -30, -30,
   -50, -30, -30, -30, -30, -30, -30, -50,
]


def _mirror_sq(sq: int) -> int:
    """Mirror a square across the horizontal midline (rank flip)."""
    return sq ^ 56


def _pst_value(ptype: int, color: int, sq: int, endgame: bool) -> int:
    if ptype == PAWN:
        table = PAWN_PST
    elif ptype == KNIGHT:
        table = KNIGHT_PST
    elif ptype == BISHOP:
        table = BISHOP_PST
    elif ptype == ROOK:
        table = ROOK_PST
    elif ptype == QUEEN:
        table = QUEEN_PST
    elif ptype == KING:
        table = KING_PST_END if endgame else KING_PST_MID
    else:
        return 0

    if color == WHITE:
        return table[sq]
    return table[_mirror_sq(sq)]


# ---------------------------------------------------------------------------
# Pawn structure helpers
# ---------------------------------------------------------------------------

def _pawn_structure_score(board: Board, color: int) -> int:
    """Evaluate doubled, isolated, and passed pawns for ``color``."""
    score = 0
    enemy = opp(color)
    direction = 1 if color == WHITE else -1
    start_rank = 1 if color == WHITE else 6
    last_rank = 7 if color == WHITE else 0

    # Collect pawn squares by file
    pawns_by_file = {f: [] for f in range(8)}
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None and piece == (color, PAWN):
            pawns_by_file[file_of(sq)].append(sq)

    for f in range(8):
        pawns = pawns_by_file[f]
        for sq in pawns:
            r = rank_of(sq)

            # Doubled pawns: more than one pawn on a file
            if len(pawns) > 1:
                score -= 10

            # Isolated pawn: no friendly pawn on adjacent files
            isolated = True
            for df in (-1, 1):
                tf = f + df
                if 0 <= tf < 8:
                    if any(file_of(psq) == tf for psq in pawns_by_file[tf] if psq != sq):
                        isolated = False
                        break
            if isolated:
                score -= 15

            # Passed pawn: no enemy pawn ahead on this or adjacent files
            passed = True
            for df in (-1, 0, 1):
                tf = f + df
                if not (0 <= tf < 8):
                    continue
                # Squares ahead of this pawn toward promotion
                step = r + direction
                while 0 <= step < 8:
                    ahead_sq = square(tf, step)
                    piece = board.piece_at(ahead_sq)
                    if piece is not None and piece == (enemy, PAWN):
                        passed = False
                        break
                    step += direction
                if not passed:
                    break
            if passed:
                # Bonus scales with how close to promotion
                rank_progress = r - start_rank if color == WHITE else (start_rank - r)
                score += 20 + 10 * rank_progress

    return score


# ---------------------------------------------------------------------------
# King safety
# ---------------------------------------------------------------------------

# Pawn shields around the king (file offsets relative to king file)
_KING_SHIELD_FILES = (-1, 0, 1)
_KING_SHIELD_RANKS = (1, 2) if False else None  # set per color below

def _king_safety_score(board: Board, color: int) -> int:
    """Evaluate king safety: pawn shield and nearby enemy attacks."""
    score = 0
    king_sq = board.king_square(color)
    kf = file_of(king_sq)
    kr = rank_of(king_sq)
    enemy = opp(color)
    direction = 1 if color == WHITE else -1  # direction enemy pawns advance toward king

    # Pawn shield: friendly pawns in front of the king
    shield = 0
    for df in _KING_SHIELD_FILES:
        tf = kf + df
        if not (0 <= tf < 8):
            continue
        # "in front" means toward the enemy's side (away from own back rank)
        for step in (1, 2):
            tr = kr + step * direction
            if not (0 <= tr < 8):
                continue
            sq = square(tf, tr)
            piece = board.piece_at(sq)
            if piece is not None and piece == (color, PAWN):
                shield += 1
                break  # count each file once
    score += 10 * shield

    # Penalty for enemy pieces attacking squares around the king
    attack_penalty = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            tf, tr = kf + df, kr + dr
            if not (0 <= tf < 8 and 0 <= tr < 8):
                continue
            sq = square(tf, tr)
            if board.square_attacked(sq, enemy):
                attack_penalty += 1
    score -= 15 * attack_penalty

    return score


# ---------------------------------------------------------------------------
# Mobility
# ---------------------------------------------------------------------------

def _mobility_score(board: Board, color: int) -> int:
    """Count pseudo-legal moves for ``color`` (excluding king moves).

    Legal move generation (make/unmake + attacked checks per move) inside
    evaluation dominated search time. Mobility is a heuristic signal, so
    pseudo-legal counts are fine here and several times cheaper. We still
    use a board copy with ``side_to_move`` set to ``color`` to avoid
    mutating the live board during search.
    """
    board_copy = board.copy()
    board_copy.side_to_move = color
    moves = board_copy.generate_moves()
    count = 0
    for m in moves:
        piece = board_copy.piece_at(m.from_sq)
        if piece is not None and piece[0] == color and piece[1] != KING:
            count += 1
    return count


# ---------------------------------------------------------------------------
# Endgame detection
# ---------------------------------------------------------------------------

def _is_endgame(board: Board) -> bool:
    """Simple endgame detection: no queens, or reduced material."""
    def count(ptype: int, color: int) -> int:
        return sum(
            1 for sq in range(64)
            if board.piece_at(sq) == (color, ptype)
        )

    white_queens = count(QUEEN, WHITE)
    black_queens = count(QUEEN, BLACK)
    if white_queens == 0 and black_queens == 0:
        return True

    # Minor pieces + rooks total
    def non_pawn_material(color: int) -> int:
        total = 0
        for ptype in (KNIGHT, BISHOP, ROOK, QUEEN):
            total += count(ptype, color) * MATERIAL[ptype]
        return total

    return non_pawn_material(WHITE) <= 1500 and non_pawn_material(BLACK) <= 1500


# ---------------------------------------------------------------------------
# Public evaluation
# ---------------------------------------------------------------------------

MOBILITY_WEIGHT = 5
KING_SAFETY_WEIGHT = 1


def evaluate(board: Board) -> int:
    """Return a centipawn score from the side-to-move's perspective.

    Positive means the side to move is ahead.
    """
    color = board.side_to_move
    enemy = opp(color)
    endgame = _is_endgame(board)

    # Material + PST
    score = 0
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        pcolor, ptype = piece
        mat = MATERIAL[ptype]
        pst = _pst_value(ptype, pcolor, sq, endgame)
        value = mat + pst
        if pcolor == color:
            score += value
        else:
            score -= value

    # Pawn structure (from each side's perspective)
    score += _pawn_structure_score(board, color)
    score -= _pawn_structure_score(board, enemy)

    # King safety
    score += KING_SAFETY_WEIGHT * _king_safety_score(board, color)
    score -= KING_SAFETY_WEIGHT * _king_safety_score(board, enemy)

    # Mobility
    score += MOBILITY_WEIGHT * _mobility_score(board, color)
    score -= MOBILITY_WEIGHT * _mobility_score(board, enemy)

    # Small tempo bonus for side to move
    score += 10

    # Optional embedded neural brain. Weight defaults to 0.0 (handcrafted
    # only) and only rises via MAXXINE_NEURAL_WEIGHT after the benchmark
    # gauntlet shows the blend actually wins games. If the brain file or
    # numpy is missing, this is a no-op — never a silent fake eval.
    from .brain import load_brain, neural_weight

    weight = neural_weight()
    if weight > 0.0:
        brain = load_brain()
        if brain is not None:
            neural_cp = brain.evaluate_cp(board)
            score = int(round((1.0 - weight) * score + weight * neural_cp))

    return score
