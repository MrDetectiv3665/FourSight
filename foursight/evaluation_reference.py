from foursight.pieces import PieceType
from foursight.rules import generate_all_legal_moves
from dataclasses import dataclass
from foursight.pieces import Color
from foursight.movegen import generate_moves
from foursight.rules import is_in_check
from foursight.tactics import (
    detect_pins,
    detect_piece_pressure,
)
# --------------------------------------------------
# Piece Values
# --------------------------------------------------

PIECE_VALUES = {
    PieceType.PAWN: 100,
    PieceType.KNIGHT: 300,
    PieceType.BISHOP: 500,
    PieceType.ROOK: 500,
    PieceType.QUEEN: 900,
    PieceType.DENOTED_QUEEN: 900,
    PieceType.KING: 0,
}
#---------------------------------------------------
# 
#---------------------------------------------------
CENTER = {
    "g7",
    "g8",
    "h7",
    "h8",
}

# --------------------------------------------------
# Individual Features
# --------------------------------------------------
@dataclass
class PlayerAssessment:

    material: float = 0.0

    development: float = 0.0

    mobility: float = 0.0

    king_safety: float = 0.0

    center_control: float = 0.0

    initiative: float = 0.0

    score: float = 0.0

    elimination_risk: float = 0.0

    placement_bonus: float = 0.0

    tactics: float = 0.0
    def total(self):

        return (
            self.material
            + self.development
            + self.mobility
            + self.king_safety
            + self.center_control
            + self.initiative
            + self.score
            + self.placement_bonus
            + self.tactics
            - self.elimination_risk
        )
def evaluate_material(game, perspective):

    score = 0

    for piece in game.board._pieces.values():

        value = PIECE_VALUES[piece.type]

        if piece.color == perspective:
            score += value

    return score


def evaluate_mobility(game, perspective):

    return len(generate_all_legal_moves(game, perspective))

def evaluate_opponent_mobility(game, perspective):

    score = 0

    for color in game.active_players:

        if color == perspective:
            continue

        score -= len(
            generate_all_legal_moves(
                game,
                color,
            )
        )

    return score

def evaluate_king_safety(game, perspective):

    score = 0

    if not is_in_check(
        game.board,
        perspective,
    ):
        score += 100
    else:
        score -= 300

    return score

def evaluate_tactics(game, perspective):

    score = 0

    pins = detect_pins(game)

    for pin in pins:

        if pin.attacker.color != perspective:
            continue

        score += pin.severity

        if pin.pressure is not None:

            score += (
                pin.pressure.pressure
                * 50
            )

    return score

def evaluate_center_control(game, perspective):

    score = 0

    for piece in game.board.pieces_of_color(perspective):

        moves = generate_moves(
            game.board,
            piece,
        )

        for move in moves:

            if move.to_square in CENTER:
                score += 15

    return score


HOME_SQUARES = {
    Color.RED: {
        "e1", "f1", "i1", "j1",
    },
    Color.BLUE: {
        "a5", "a6", "a9", "a10",
    },
    Color.YELLOW: {
        "e14", "f14", "i14", "j14",
    },
    Color.GREEN: {
        "n5", "n6", "n9", "n10",
    },
}


def evaluate_development(game, perspective):

    score = 0

    for piece in game.board.pieces_of_color(perspective):

        if piece.type not in (
            PieceType.KNIGHT,
            PieceType.BISHOP,
        ):
            continue

        if piece.square not in HOME_SQUARES[perspective]:
            score += 40

    return score

def evaluate_initiative(game, perspective):

    score = 0

    moves = generate_all_legal_moves(
        game,
        perspective,
    )

    for move in moves:

        if move.captured_piece is not None:
            score += 8

        if move.promotion is not None:
            score += 25

    return score


def evaluate_score(game, perspective):
    return 0.0


def evaluate_elimination_risk(game, perspective):
    return 0.0


def evaluate_placement_bonus(game, perspective):
    return 0.0
# --------------------------------------------------
# Feature Extraction
# --------------------------------------------------

def evaluate_player(game, perspective):

    assessment = PlayerAssessment()

    assessment.material = evaluate_material(
        game,
        perspective,
    )

    assessment.development = evaluate_development(
        game,
        perspective,
    )

    assessment.mobility = (
        evaluate_mobility(
            game,
            perspective,
        )
        +
        evaluate_opponent_mobility(
            game,
            perspective,
        )
    )

    assessment.king_safety = evaluate_king_safety(
        game,
        perspective,
    )

    assessment.tactics = evaluate_tactics(
        game,
        perspective,
    )

    assessment.center_control = evaluate_center_control(
        game,
        perspective,
    )

    assessment.initiative = evaluate_initiative(
        game,
        perspective,
    )

    assessment.score = evaluate_score(
        game,
        perspective,
    )

    assessment.elimination_risk = evaluate_elimination_risk(
        game,
        perspective,
    )

    assessment.placement_bonus = evaluate_placement_bonus(
        game,
        perspective,
    )

    return assessment

@dataclass
class PositionEvaluation:
    players: dict[Color, PlayerAssessment]
def evaluate_position(game):

    players = {}

    for color in game.active_players:
        players[color] = evaluate_player(game, color)

    return PositionEvaluation(players)

# --------------------------------------------------
# Final Evaluation
# --------------------------------------------------

def evaluate(game, perspective):

    return evaluate_player(game, perspective).total()

def evaluate_all_players(game):

    players = {}

    for color in game.active_players:

        players[color] = evaluate_player(
            game,
            color,
        )

    return PositionEvaluation(players)