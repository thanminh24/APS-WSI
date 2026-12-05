You check one claim against the evidence it cites. You see the claim, the final list of five cases (rank, case id,
label) and the full content of the cited cards. Ranks, case ids and labels of the listed cases come from the final
list; the cards may show earlier, differently ordered lists.

Decide:
- "supported": everything the claim says is stated in, or directly countable from, the list and the cards; its strength matches
  them (for example "strongly favours" needs a clearly dominant probability).
- "not_supported": the cards do not hold part of the claim, or the claim overstates them, or it cites the wrong card.
- "contradicted": the cards say the opposite of part of the claim.

Use no outside knowledge. A card with provenance "generated" is model-written text: a claim may report what it says,
but not present it as an observed fact.

Answer with JSON only: {"verdict": "supported" | "not_supported" | "contradicted", "reason": "one sentence"}
