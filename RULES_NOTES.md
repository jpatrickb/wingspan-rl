# Rules notes: exact vs approximated

## Implemented as printed (base game only; no expansions, no Automa,
no Swift-Start cards)

- Setup: 5 birds / 2 bonus / 1 food of each type; keep k birds discarding k
  food; keep 1 bonus. 3-card tray, 5 dice in feeder, 4 random goal tiles
  with random faces, green or blue board.
- 4 rounds, 8/7/6/5 turns; habitat benefit tables and conversions
  (forest: discard card → +1 die; grassland: pay food → +1 egg; wetland:
  discard egg → +1 card), taken before brown powers.
- Brown powers right-to-left, all optional; white on play; pink once between
  turns, never on your own turn.
- Egg cost by column 0/1/1/2/2; food costs incl. wild, slash (pay 1 of the
  listed types), and the 2-for-1 substitution when playing a bird only.
- Dice: invertebrate/seed split face counts as its own face; empty feeder
  rerolls all 5 immediately; when all remaining dice show one face you may
  reroll before gaining food from the feeder (offered at each gain).
- Tray refills at end of the active player's turn; whole tray discarded and
  redrawn at round end; deck/bonus-deck reshuffle from discards.
- Predator hunt: tuck if wingspan < threshold, else discard. Predator roll:
  roll dice not in the feeder; cache 1 if the named food appears.
- Round goals: green majority points 4/1/0, 5/2/1, 6/3/2, 7/4/3 with
  tie-sharing rounded down and ≥1 required to score; blue 1/item max 5.
  Star (wild) nests count as every nest type.
- Final scoring: bird points + bonus cards + goal points + eggs + cached
  food + tucked cards; tiebreak most unused food, then shared win.
- Bonus cards scored from per-bird qualifying flags in the dataset
  (name-based cards included), with state-dependent cards (Ecologist,
  Oologist, Breeding Manager, Visionary Leader) computed from the board.

## Conventions / approximations (documented deviations)

1. **Setup choices are sequential** (first player first), not simultaneous.
   Hands/bonus cards are treated as hidden information in observations.
2. **Pink powers resolve at trigger points**: after the base habitat
   benefit/conversion and before the brown sweep (lay-eggs / rodent-gain
   triggers), after each brown power (predator-success triggers), and after
   a bird is played. Owners resolve clockwise from the next player; declining
   preserves the power for a later trigger; each fires at most once between
   its owner's turns. Ordering among multiple owners is not fully specified
   in the sources we could verify, so clockwise is a convention.
3. **Conversion timing**: the optional conversion is offered after the base
   habitat benefit and before brown powers, as printed.
4. **"Gain all [invertebrate] in the birdfeeder"** also takes split
   invertebrate/seed dice (as invertebrate). Reasonable reading; unverified.
5. **Egg-eater food** ("gain 1/2 [wild] from the supply") is modeled as
   choosing each gained food's type, which matches the wild icon.
6. **Anatomist** uses the base printing (4+ birds = 7). A later reprint
   pays 6; pick via `bonus_score` if your copy differs.
7. **Backyard Birder** threshold corrected to 7+ birds for 6 points
   (dataset string said 6+, overlapping its own 5–6 tier).
8. **Omnivore Expert** is named "Omnivore Specialist" in the dataset;
   scoring is by the wild-cost flag either way.
9. Food/egg **supply is unlimited** (printed game: use substitutes), so no
   supply-exhaustion cache substitution is modeled.
10. Single-option decisions are auto-applied (except turn actions), so step
    counts differ from a literal "confirm every choice" interface.

## Known limitations / next steps

- Engine state is an explicit frame stack and **cloneable** at any decision
  point (`Game.clone()`, ~50 µs mid-game), including inside power and
  pink-power resolution. Clones are perfect-information: deck order and
  hidden hands are copied as-is, so search that must not peek needs its own
  hidden-information determinization.
- Observation excludes opponents' hands/bonus (hidden) and does not encode
  which specific birds opponents have played beyond summaries; extend the
  opponent block if your algorithm needs full public-board encoding.
- No Automa/solo mode, no expansions (European teal/yellow powers, Oceania
  nectar), no Swift-Start.
- Power coverage: all 164 powered base birds dispatch through implemented
  effect templates; a stress test with powers always used exercised every
  template without hitting the unimplemented-power guard. Individual card
  interactions (e.g. move + repeat chains) follow the general rules above
  but have not been verified card-by-card against official rulings.
