from dataclasses import dataclass, field


@dataclass
class MoveExplanation:

    objectives: list[str] = field(default_factory=list)

    ideas: list[str] = field(default_factory=list)

    risks: list[str] = field(default_factory=list)
def explain_move(
    game,
    move,
    before,
    after,
):
    explanation = MoveExplanation()

    #
    # Captures
    #

    if move.captured_piece is not None:

        explanation.objectives.append(
            f"Wins a {move.captured_piece.type.name.lower()}."
        )

    #
    # Promotions
    #

    if move.promotion is not None:

        explanation.objectives.append(
            "Promotes a pawn into a stronger piece."
        )

    #
    # Mobility
    #

    if after.mobility > before.mobility + 4:

        explanation.ideas.append(
            "Creates additional possibilities for future moves."
        )

    #
    # King safety
    #

    if after.king_safety < before.king_safety:

        explanation.risks.append(
            "Leaves the king less protected."
        )

    return explanation