# 0104. The claim's reader reads as its pre-registrations state

Status: accepted, 2026-12-08; amends ADR 0081's printed interval and ADR 0100's Holm's list: by
rung, Hall's reader prints the interval it inverts; a comparison predicted to fail leaves Holm's
list; the worlds one seed draws are one case; a sampler's flag that is not a number is past the
bounds; the recorded arms' reader is named. Read again on M3's, M4's and M5's records, no verdict
moves; each line that moves is listed below.

## Context

Reading M2 to M5, five notes on `scorecard.claim` and `scorecard.report` were recorded and left as
they were, since none moved a decision:

1. **Holm's list counted comparisons the claim does not claim.** The pre-registrations of M4 and
   M5 state "Holm's step-down over the claim's comparisons", and a comparison predicted to fail is
   "not claimed". ADR 0100 kept such comparisons in Holm's list, so M3's list ran over 88
   comparisons where 83 are claimed, and M4's over 148 where 128 are.
2. **A printed word was Hall's while the printed interval was Student's.** By rung, the word, the
   within and the levels are Hall's (ADR 0081), and the interval was Student's. On a skewed sample
   the two part: M4's family 1 at k = 4 against PyMC-Marketing printed `loses to` with an interval
   that holds 0, and M3's family 12 at k = 0 against `robyn tuned` printed `within` and `beats`
   with a Student upper end of +0.055.
3. **Family 17's twins were read as independent worlds.** The bench draws the twins `curve` and
   `line` from one seed each (`causaldyn_bench.scorecard.twins`), so both environments read the
   same 120 seeds, and the reader pooled the 240 worlds as if each were its own draw.
4. **`scorecard.report.past` did not do what its docstring and ADR 0035 say.** Both say a sampler's
   flag that is not a number is past the bounds; the code read only a missing flag so, since a
   NaN compares false with any bound.
5. **The recorded arms' reader was named nowhere a reading's reader looks.** `claim read
   --recorded` reads each recorded arm by its paired Student-t interval and that interval's sign,
   whatever reader the claim reads; M5's pre-registration does not say so, and an independent
   recomputation that read Hall's word differed on one line.

## Decision

- **Holm's step-down runs over the claimed comparisons**: those of the claim, compared, and not
  predicted to fail. Where it leaves some out, its line names how many: `over the 128 claimed
  comparisons, the 20 not claimed left out`. A comparison predicted to fail still prints its own
  word and level, unadjusted.
- **By rung, every number on a comparison's line is its reader's.** Under Hall's reader the
  interval printed is the one his reading inverts: its lower end `mean - sigma g_c^-1(z) / sqrt(n)`,
  where the reading of a loss turns, and its upper end `mean + sigma g_(-c)^-1(z) / sqrt(n)`, where
  the reading of the claim turns, `sigma` on divisor `n`, `c` the differences' skewness over
  `3 sqrt(n)`, `z` the gate's one boundary (`scorecard.claim.hall_interval`). So the comparison is
  within the margin where the upper end lies below it, it `beats` the rival where the upper end lies
  below 0, and it `loses to` it where the lower end lies above 0. The status quo's fallback reading
  prints its interval by the same reader. The line ends `by Hall's reader`. A run that does not
  read by rung, M2's, prints as before: Student's word and interval, `by Hall's reader, the
  interval Student's`. `validation/hall_reader.mac`'s STEP 6 holds the two ends to 40 digits, and
  checks that Hall's `g` of each end reaches `z` and that the claim's reading is within exactly
  where the upper end lies below the margin.
- **A seed is one case.** Where some worlds of a look share a seed, the reader reads each such seed
  as one case, each arm at the mean of its regrets over the seed's worlds (`by_seed`): in a
  comparison's complete cases, in its fallback, in the recorded arms' readings and in the gain lines
  beside the claim. A seed whose one twin failed is a case of the other alone. A line that reads
  such cases counts them. A family whose worlds each have a seed of their own, every family but
  17, reads as before, byte for byte.
- **A sampler's flag that is not a number is past the bounds** (`scorecard.report._beyond`), as
  ADR 0035 decided.
- **`claim read --recorded` names its reader** on its first line: each recorded arm by its paired
  95 % Student-t interval and that interval's sign, whatever reader the claim reads. M2's to M5's
  pre-registrations are frozen and stamped by their SHA-256 in every run's declaration, so they are
  not edited: their recorded arms were read so, and the reading now says it. A later
  pre-registration names it where it names `claim read --recorded`.

## Consequences

The recorded readings of M3, M4 and M5 were read again, at the commit before this change and at
this change, with the bench at the commit CI pins, from each root's `run.json` and `scores.jsonl`.
No verdict moves: every family and rung prints the same word and level, and Holm's losses among the
claimed comparisons are the same. The lines that move:

The readings at the commit before (main at `7f25e16`):

- **M5's** is its recorded reading byte for byte, SHA-256
  `9257574cf8635b1864e5f73c0c1ca628414924ad35437610cf3317330aef4cff`, 188 lines.
- **M4's** is the reading of 2026-11-23 at `4d89ee2`, SHA-256
  `00353f04b97b7f5cacb1b141f4b87ad704dc9c2ca95ab27e49d0f10bd32e9bb3`, 1 704 lines: the recorded
  reading and the 225 lines of the joined roots' variants.
- **M3's** is its recorded reading and 546 lines of the joined roots' variants, which `4d89ee2`
  added, none removed: SHA-256 `2f84ddcd80e61586f43c4eb70bc5468d32fe73dbb66228eaba475da8d51b217a`,
  2 974 lines.

At this change, no line is added or removed: M3's reading moves on 389 of its 2 974 lines
(SHA-256 `7033022d47416d7fde8d4692e0cf19e5f7e0e4f8d523cfabbe063e3b31deaa48`), M4's on 253 of
1 704 (`d76d6338f3bf51e15a20adebc4544803fcbc1c6c1dc9a2506c664f12dfa35656`), M5's on 26 of 188
(`929ba7ff4d3f965cc0c7245a9b188d0f91df98581c1753d2c1eba9ddf54d154c`).

- **No verdict moves.** The verdict lines and the headline line, 39 in M3, 31 in M4 and 6 in M5,
  are the same to the byte. No comparison's within or level moves.
- **Holm's list.** M3's runs over the 83 claimed comparisons, the 5 not claimed left out, and
  finds the same two losses. M4's runs over the 128 claimed comparisons, the 20 not claimed left
  out, and finds the same three losses among them, families 0, 3 and 6 at k = 4 against
  PyMC-Marketing. Family 4's two losses at k = 0, against Orbit and PyMC-Marketing, predicted to
  fail, leave the list; their own lines still read `loses to`. M5 predicts no failure, and its line
  does not move.
- **Hall's interval.** Every compared line of the claim, 230 in M3, 150 in M4 and 25 in M5, prints
  Hall's interval and fallback interval and ends `by Hall's reader`; a line not compared or not
  read changes its ending only. M4's family 1 at k = 4 against PyMC-Marketing, `loses to`, now
  prints [+0.0002, +0.0218] for [−0.0013, +0.0194]; M3's family 12 at k = 0 against `robyn tuned`,
  `within` and `beats`, prints [−1.1631, −0.0278] for [−0.4753, +0.0545].
- **Family 17 by seed.** Its lines read 120 cases where they read 240 worlds (60 for 120 in M3).
  One word of the claim moves: family 17 at k = 0, `margin held` less PyMC-Marketing, `ties` becomes
  `beats` (M3 line 110, exploratory; M4 line 104, in a verdict that holds at 1e-12 either way): the
  twins' differences offset each other, and their seed's mean spreads less than the pooled worlds
  did. Six words of the recorded arms move, all on family 17: M3 lines 1392, 1433, 1439, 1475 and
  1527, M4 line 1296. The gain line of family 17 at k = 0 in M4 (line 198) and the default less
  `dlm cvar 0.1` in M3 (line 288) read by seed too. Every other family's lines move only as Hall's
  interval moves them, or not at all.
- **The recorded arms' first line** names their reader in each run: M3 line 298, M4 line 204,
  M5 line 43.
- **A flag that is not a number** moves no line: no sampler flag of M3, M4 or M5 is one, and the
  reading of every fit past the bounds is the same.

Each line that moves, by its number in the reading at both commits: a comparison's interval and
word, its fallback's interval and its cases before and after, or the whole line where it is not a
comparison's. The published record (`evidence/results/m3_record.json`, `m4_record.json` and
`m5_record.json`) holds the recorded readings and is not read again here.

| Run | Line | Comparison | Before | After |
|---|---|---|---|---|
| M3 | 1 | family 1, k = 0, margin held less status quo | [-0.2223, -0.1351] beats; fallback [-0.2223, -0.1351]; 240 cases | [-0.2249, -0.1378] beats; fallback [-0.2249, -0.1378]; 240 cases |
| M3 | 2 | family 1, k = 0, margin held less equal split | [-0.1957, -0.1060] beats; fallback [-0.1957, -0.1060]; 240 cases | [-0.1991, -0.1093] beats; fallback [-0.1991, -0.1093]; 240 cases |
| M3 | 3 | family 1, k = 0, margin held less meridian | [-0.1418, -0.0706] beats; fallback [-0.1418, -0.0706]; 240 cases | [-0.1424, -0.0717] beats; fallback [-0.1424, -0.0717]; 240 cases |
| M3 | 4 | family 1, k = 0, margin held less pymc-marketing | [-0.2248, -0.1063] beats; fallback [-0.2248, -0.1063]; 240 cases | [-0.2279, -0.1097] beats; fallback [-0.2279, -0.1097]; 240 cases |
| M3 | 5 | family 1, k = 0, margin held less orbit | [-0.2492, -0.1103] beats; fallback [-0.2492, -0.1103]; 240 cases | [-0.2519, -0.1137] beats; fallback [-0.2519, -0.1137]; 240 cases |
| M3 | 6 | family 14, k = 0, margin held less status quo | [-0.4974, -0.3481] beats; fallback [-0.4974, -0.3481]; 240 cases | [-0.5041, -0.3542] beats; fallback [-0.5041, -0.3542]; 240 cases |
| M3 | 7 | family 14, k = 0, margin held less equal split | [-0.7838, -0.6121] beats; fallback [-0.7838, -0.6121]; 240 cases | [-0.7882, -0.6170] beats; fallback [-0.7882, -0.6170]; 240 cases |
| M3 | 8 | family 14, k = 0, margin held less meridian | [-0.2424, -0.1275] beats; fallback [-0.2424, -0.1275]; 240 cases | [-0.2473, -0.1321] beats; fallback [-0.2473, -0.1321]; 240 cases |
| M3 | 9 | family 14, k = 0, margin held less pymc-marketing | [-0.2296, -0.1066] beats; fallback [-0.2296, -0.1066]; 240 cases | [-0.2331, -0.1104] beats; fallback [-0.2331, -0.1104]; 240 cases |
| M3 | 10 | family 14, k = 0, margin held less orbit | [-0.4553, -0.2805] beats; fallback [-0.4553, -0.2805]; 240 cases | [-0.4595, -0.2853] beats; fallback [-0.4595, -0.2853]; 240 cases |
| M3 | 11 | family 15, k = 0, margin held less status quo | [-0.0230, -0.0110] beats; fallback [-0.0230, -0.0110]; 100 cases | [-0.0226, -0.0107] beats; fallback [-0.0226, -0.0107]; 100 cases |
| M3 | 12 | family 15, k = 0, margin held less equal split | [-0.0662, -0.0542] beats; fallback [-0.0662, -0.0542]; 100 cases | [-0.0657, -0.0538] beats; fallback [-0.0657, -0.0538]; 100 cases |
| M3 | 13 | family 15, k = 0, margin held less meridian | [-0.0374, -0.0198] beats; fallback [-0.0374, -0.0198]; 100 cases | [-0.0369, -0.0196] beats; fallback [-0.0369, -0.0196]; 100 cases |
| M3 | 14 | family 15, k = 0, margin held less pymc-marketing | [+0.0100, +0.0281] loses to; fallback [+0.0084, +0.0261]; 96 cases | [+0.0096, +0.0274] loses to; fallback [+0.0081, +0.0256]; 96 cases |
| M3 | 15 | family 15, k = 0, margin held less orbit | [-0.0507, -0.0269] beats; fallback [-0.0507, -0.0269]; 100 cases | [-0.0508, -0.0274] beats; fallback [-0.0508, -0.0274]; 100 cases |
| M3 | 16 | family 4, k = 0, margin held less status quo | [-0.1996, -0.1323] beats; fallback [-0.1996, -0.1323]; 240 cases | [-0.2011, -0.1340] beats; fallback [-0.2011, -0.1340]; 240 cases |
| M3 | 17 | family 4, k = 0, margin held less equal split | [-0.3401, -0.2549] beats; fallback [-0.3401, -0.2549]; 240 cases | [-0.3426, -0.2575] beats; fallback [-0.3426, -0.2575]; 240 cases |
| M3 | 18 | family 4, k = 0, margin held less meridian | [-0.0716, -0.0043] beats; fallback [-0.0716, -0.0043]; 240 cases | [-0.0711, -0.0042] beats; fallback [-0.0711, -0.0042]; 240 cases |
| M3 | 19 | family 4, k = 0, margin held less pymc-marketing | [+0.1359, +0.2320] loses to; fallback [+0.1359, +0.2320]; 240 cases | [+0.1362, +0.2317] loses to; fallback [+0.1362, +0.2317]; 240 cases |
| M3 | 20 | family 4, k = 0, margin held less orbit | [+0.1185, +0.2230] loses to; fallback [+0.1185, +0.2230]; 240 cases | [+0.1189, +0.2226] loses to; fallback [+0.1189, +0.2226]; 240 cases |
| M3 | 21 | family 6, k = 0, margin held less status quo | [-0.1079, -0.0584] beats; fallback [-0.1079, -0.0584]; 240 cases | [-0.1082, -0.0590] beats; fallback [-0.1082, -0.0590]; 240 cases |
| M3 | 22 | family 6, k = 0, margin held less equal split | [-0.0878, -0.0453] beats; fallback [-0.0878, -0.0453]; 240 cases | [-0.0883, -0.0460] beats; fallback [-0.0883, -0.0460]; 240 cases |
| M3 | 23 | family 6, k = 0, margin held less meridian | [-0.0752, -0.0252] beats; fallback [-0.0752, -0.0252]; 240 cases | [-0.0756, -0.0260] beats; fallback [-0.0756, -0.0260]; 240 cases |
| M3 | 24 | family 6, k = 0, margin held less pymc-marketing | [-0.3108, -0.2042] beats; fallback [-0.3108, -0.2042]; 240 cases | [-0.3119, -0.2060] beats; fallback [-0.3119, -0.2060]; 240 cases |
| M3 | 25 | family 6, k = 0, margin held less orbit | [-0.4258, -0.3137] beats; fallback [-0.4258, -0.3137]; 240 cases | [-0.4262, -0.3149] beats; fallback [-0.4262, -0.3149]; 240 cases |
| M3 | 26 | family 1, k = 4, gs held less status quo | [-0.3326, -0.2419] beats; fallback [-0.3326, -0.2419]; 240 cases | [-0.3352, -0.2447] beats; fallback [-0.3352, -0.2447]; 240 cases |
| M3 | 27 | family 1, k = 4, gs held less equal split | [-0.3093, -0.2096] beats; fallback [-0.3093, -0.2096]; 240 cases | [-0.3124, -0.2128] beats; fallback [-0.3124, -0.2128]; 240 cases |
| M3 | 28 | family 1, k = 4, gs held less meridian | [-0.1312, -0.0739] beats; fallback [-0.1312, -0.0739]; 240 cases | [-0.1299, -0.0728] beats; fallback [-0.1299, -0.0728]; 240 cases |
| M3 | 29 | family 1, k = 4, gs held less pymc-marketing | [+0.0019, +0.0553] loses to; fallback [+0.0019, +0.0553]; 240 cases | [+0.0064, +0.0636] loses to; fallback [+0.0064, +0.0636]; 240 cases |
| M3 | 30 | family 1, k = 4, gs held less orbit | [-0.0427, +0.0321] ties; fallback [-0.0427, +0.0321]; 240 cases | [-0.0388, +0.0368] ties; fallback [-0.0388, +0.0368]; 240 cases |
| M3 | 31 | family 14, k = 4, gs held less status quo | [-0.5189, -0.3381] beats; fallback [-0.5189, -0.3381]; 240 cases | [-0.5249, -0.3442] beats; fallback [-0.5249, -0.3442]; 240 cases |
| M3 | 32 | family 14, k = 4, gs held less equal split | [-0.8080, -0.5994] beats; fallback [-0.8080, -0.5994]; 240 cases | [-0.8129, -0.6050] beats; fallback [-0.8129, -0.6050]; 240 cases |
| M3 | 33 | family 14, k = 4, gs held less meridian | [-0.2777, -0.1468] beats; fallback [-0.2777, -0.1468]; 240 cases | [-0.2835, -0.1521] beats; fallback [-0.2835, -0.1521]; 240 cases |
| M3 | 34 | family 14, k = 4, gs held less pymc-marketing | [-0.1776, -0.0608] beats; fallback [-0.1776, -0.0608]; 240 cases | [-0.1834, -0.0659] beats; fallback [-0.1834, -0.0659]; 240 cases |
| M3 | 35 | family 14, k = 4, gs held less orbit | [-0.3295, -0.1664] beats; fallback [-0.3295, -0.1664]; 240 cases | [-0.3347, -0.1717] beats; fallback [-0.3347, -0.1717]; 240 cases |
| M3 | 36 | family 15, k = 4, gs held less status quo | [-0.1081, -0.0950] beats; fallback [-0.1081, -0.0950]; 100 cases | [-0.1066, -0.0906] beats; fallback [-0.1066, -0.0906]; 100 cases |
| M3 | 37 | family 15, k = 4, gs held less equal split | [-0.1512, -0.1381] beats; fallback [-0.1512, -0.1381]; 100 cases | [-0.1497, -0.1338] beats; fallback [-0.1497, -0.1338]; 100 cases |
| M3 | 38 | family 15, k = 4, gs held less meridian | [+0.0055, +0.0185] loses to; fallback [+0.0055, +0.0185]; 100 cases | [+0.0070, +0.0229] loses to; fallback [+0.0070, +0.0229]; 100 cases |
| M3 | 39 | family 15, k = 4, gs held less pymc-marketing | [+0.0008, +0.0135] loses to; fallback [-0.0036, +0.0107]; 96 cases | [+0.0024, +0.0321] loses to; fallback [-0.0024, +0.0125]; 96 cases |
| M3 | 40 | family 15, k = 4, gs held less orbit | [+0.0048, +0.0178] loses to; fallback [+0.0048, +0.0178]; 100 cases | [+0.0063, +0.0222] loses to; fallback [+0.0063, +0.0222]; 100 cases |
| M3 | 41 | family 4, k = 4, gs held less status quo | [-0.4934, -0.4010] beats; fallback [-0.4934, -0.4010]; 240 cases | [-0.4946, -0.4027] beats; fallback [-0.4946, -0.4027]; 240 cases |
| M3 | 42 | family 4, k = 4, gs held less equal split | [-0.6404, -0.5170] beats; fallback [-0.6404, -0.5170]; 240 cases | [-0.6422, -0.5195] beats; fallback [-0.6422, -0.5195]; 240 cases |
| M3 | 43 | family 4, k = 4, gs held less meridian | [-0.1925, -0.1389] beats; fallback [-0.1925, -0.1389]; 240 cases | [-0.1930, -0.1397] beats; fallback [-0.1930, -0.1397]; 240 cases |
| M3 | 44 | family 4, k = 4, gs held less pymc-marketing | [-0.1385, -0.0746] beats; fallback [-0.1385, -0.0746]; 240 cases | [-0.1417, -0.0774] beats; fallback [-0.1417, -0.0774]; 240 cases |
| M3 | 45 | family 4, k = 4, gs held less orbit | [-0.1382, -0.0626] beats; fallback [-0.1382, -0.0626]; 240 cases | [-0.1392, -0.0640] beats; fallback [-0.1392, -0.0640]; 240 cases |
| M3 | 46 | family 6, k = 4, gs held less status quo | [-0.1560, -0.0950] beats; fallback [-0.1560, -0.0950]; 240 cases | [-0.1562, -0.0956] beats; fallback [-0.1562, -0.0956]; 240 cases |
| M3 | 47 | family 6, k = 4, gs held less equal split | [-0.1378, -0.0799] beats; fallback [-0.1378, -0.0799]; 240 cases | [-0.1384, -0.0809] beats; fallback [-0.1384, -0.0809]; 240 cases |
| M3 | 48 | family 6, k = 4, gs held less meridian | [-0.0600, -0.0082] beats; fallback [-0.0600, -0.0082]; 240 cases | [-0.0595, -0.0081] beats; fallback [-0.0595, -0.0081]; 240 cases |
| M3 | 49 | family 6, k = 4, gs held less pymc-marketing | [+0.0225, +0.0548] loses to; fallback [+0.0225, +0.0548]; 240 cases | [+0.0237, +0.0560] loses to; fallback [+0.0237, +0.0560]; 240 cases |
| M3 | 50 | family 6, k = 4, gs held less orbit | [-0.0840, -0.0259] beats; fallback [-0.0840, -0.0259]; 240 cases | [-0.0845, -0.0268] beats; fallback [-0.0845, -0.0268]; 240 cases |
| M3 | 51 | family 0, k = 0, margin held less status quo | [-0.1475, -0.1094] beats; fallback [-0.1475, -0.1094]; 350 cases | [-0.1468, -0.1089] beats; fallback [-0.1468, -0.1089]; 350 cases |
| M3 | 52 | family 0, k = 0, margin held less equal split | [-0.3517, -0.2869] beats; fallback [-0.3517, -0.2869]; 350 cases | [-0.3514, -0.2870] beats; fallback [-0.3514, -0.2870]; 350 cases |
| M3 | 53 | family 0, k = 0, margin held less meridian | [-0.0722, -0.0309] beats; fallback [-0.0722, -0.0309]; 350 cases | [-0.0721, -0.0310] beats; fallback [-0.0721, -0.0310]; 350 cases |
| M3 | 54 | family 0, k = 0, margin held less pymc-marketing | [-0.1754, -0.1199] beats; fallback [-0.1754, -0.1199]; 350 cases | [-0.1755, -0.1202] beats; fallback [-0.1755, -0.1202]; 350 cases |
| M3 | 55 | family 0, k = 0, margin held less orbit | [-0.2146, -0.1489] beats; fallback [-0.2146, -0.1489]; 350 cases | [-0.2143, -0.1489] beats; fallback [-0.2143, -0.1489]; 350 cases |
| M3 | 56 | family 0, k = 0, margin held less meridian tuned | [-0.1392, -0.1019] beats; fallback [-0.1392, -0.1019]; 350 cases | [-0.1387, -0.1016] beats; fallback [-0.1387, -0.1016]; 350 cases |
| M3 | 57 | family 0, k = 4, gs held less status quo | [-0.2567, -0.2276] beats; fallback [-0.2567, -0.2276]; 350 cases | [-0.2561, -0.2271] beats; fallback [-0.2561, -0.2271]; 350 cases |
| M3 | 58 | family 0, k = 4, gs held less equal split | [-0.4657, -0.4003] beats; fallback [-0.4657, -0.4003]; 350 cases | [-0.4651, -0.4001] beats; fallback [-0.4651, -0.4001]; 350 cases |
| M3 | 59 | family 0, k = 4, gs held less meridian | [-0.0853, -0.0676] beats; fallback [-0.0853, -0.0676]; 350 cases | [-0.0849, -0.0672] beats; fallback [-0.0849, -0.0672]; 350 cases |
| M3 | 60 | family 0, k = 4, gs held less pymc-marketing | [-0.0051, +0.0060] ties; fallback [-0.0051, +0.0060]; 350 cases | [-0.0041, +0.0081] ties; fallback [-0.0041, +0.0081]; 350 cases |
| M3 | 61 | family 0, k = 4, gs held less orbit | [-0.0768, -0.0505] beats; fallback [-0.0768, -0.0505]; 350 cases | [-0.0771, -0.0509] beats; fallback [-0.0771, -0.0509]; 350 cases |
| M3 | 62 | family 0, k = 4, gs held less meridian tuned | [-0.0839, -0.0635] beats; fallback [-0.0839, -0.0635]; 350 cases | [-0.0837, -0.0635] beats; fallback [-0.0837, -0.0635]; 350 cases |
| M3 | 63 | family 10, k = 0, geo eb less status quo | [-0.0765, -0.0619] beats; fallback [-0.0765, -0.0619]; 240 cases | [-0.0768, -0.0623] beats; fallback [-0.0768, -0.0623]; 240 cases |
| M3 | 64 | family 10, k = 0, geo eb less equal split | [-0.0433, -0.0327] beats; fallback [-0.0433, -0.0327]; 240 cases | [-0.0436, -0.0330] beats; fallback [-0.0436, -0.0330]; 240 cases |
| M3 | 65 | family 10, k = 0, geo eb less meridian | [-0.0355, -0.0259] beats; fallback [-0.0355, -0.0259]; 240 cases | [-0.0355, -0.0261] beats; fallback [-0.0355, -0.0261]; 240 cases |
| M3 | 66 | family 10, k = 0, geo eb less pymc-marketing | [-0.0052, -0.0003] beats; fallback [-0.0067, -0.0012]; 236 cases | [-0.0051, -0.0003] beats; fallback [-0.0068, -0.0013]; 236 cases |
| M3 | 67 | family 10, k = 0, geo eb less orbit | [-0.0486, -0.0369] beats; fallback [-0.0486, -0.0369]; 240 cases | [-0.0488, -0.0372] beats; fallback [-0.0488, -0.0372]; 240 cases |
| M3 | 68 | family 10, k = 0, geo eb less meridian tuned | [-0.0387, -0.0284] beats; fallback [-0.0387, -0.0284]; 240 cases | [-0.0389, -0.0287] beats; fallback [-0.0389, -0.0287]; 240 cases |
| M3 | 69 | family 10, k = 4, geo eb less status quo | [-0.0763, -0.0618] beats; fallback [-0.0763, -0.0618]; 240 cases | [-0.0766, -0.0621] beats; fallback [-0.0766, -0.0621]; 240 cases |
| M3 | 70 | family 10, k = 4, geo eb less equal split | [-0.0432, -0.0324] beats; fallback [-0.0432, -0.0324]; 240 cases | [-0.0435, -0.0327] beats; fallback [-0.0435, -0.0327]; 240 cases |
| M3 | 71 | family 10, k = 4, geo eb less meridian | [-0.0389, -0.0289] beats; fallback [-0.0389, -0.0289]; 240 cases | [-0.0393, -0.0293] beats; fallback [-0.0393, -0.0293]; 240 cases |
| M3 | 72 | family 10, k = 4, geo eb less pymc-marketing | [-0.0041, +0.0011] ties; fallback [-0.0098, -0.0022]; 227 cases | [-0.0040, +0.0011] ties; fallback [-0.0102, -0.0026]; 227 cases |
| M3 | 73 | family 10, k = 4, geo eb less orbit | [-0.0437, -0.0322] beats; fallback [-0.0437, -0.0322]; 240 cases | [-0.0439, -0.0325] beats; fallback [-0.0439, -0.0325]; 240 cases |
| M3 | 74 | family 10, k = 4, geo eb less meridian tuned | [-0.0423, -0.0317] beats; fallback [-0.0423, -0.0317]; 240 cases | [-0.0428, -0.0321] beats; fallback [-0.0428, -0.0321]; 240 cases |
| M3 | 75 | family 12, k = 0, margin held less status quo | [-0.0578, -0.0096] beats; fallback [-0.0578, -0.0096]; 240 cases | [-0.0607, -0.0119] beats; fallback [-0.0607, -0.0119]; 240 cases |
| M3 | 76 | family 12, k = 0, margin held less equal split | [-0.1869, -0.1028] beats; fallback [-0.1869, -0.1028]; 240 cases | [-0.1964, -0.1088] beats; fallback [-0.1964, -0.1088]; 240 cases |
| M3 | 77 | family 12, k = 0, margin held less meridian | [-0.0445, +0.0013] beats; fallback [-0.0445, +0.0013]; 240 cases | [-0.0461, -0.0004] beats; fallback [-0.0461, -0.0004]; 240 cases |
| M3 | 78 | family 12, k = 0, margin held less pymc-marketing | [-0.1010, -0.0253] beats; fallback [-0.1010, -0.0253]; 240 cases | [-0.1050, -0.0287] beats; fallback [-0.1050, -0.0287]; 240 cases |
| M3 | 79 | family 12, k = 0, margin held less orbit | [-0.2170, -0.1200] beats; fallback [-0.2170, -0.1200]; 240 cases | [-0.2216, -0.1242] beats; fallback [-0.2216, -0.1242]; 240 cases |
| M3 | 80 | family 12, k = 0, margin held less meridian tuned | [-0.0599, -0.0078] beats; fallback [-0.0599, -0.0078]; 240 cases | [-0.0636, -0.0106] beats; fallback [-0.0636, -0.0106]; 240 cases |
| M3 | 81 | family 12, k = 0, margin held less robyn | [-0.3813, +0.1078] ties; fallback [-0.3813, +0.1078]; 20 cases | [-0.9951, +0.0181] ties; fallback [-0.9951, +0.0181]; 20 cases |
| M3 | 82 | family 12, k = 0, margin held less robyn tuned | [-0.4753, +0.0545] beats; fallback [-0.4753, +0.0545]; 20 cases | [-1.1631, -0.0278] beats; fallback [-1.1631, -0.0278]; 20 cases |
| M3 | 83 | family 12, k = 4, gs held less status quo | [-0.1577, -0.0951] beats; fallback [-0.1577, -0.0951]; 240 cases | [-0.1620, -0.0984] beats; fallback [-0.1620, -0.0984]; 240 cases |
| M3 | 84 | family 12, k = 4, gs held less equal split | [-0.2861, -0.1890] beats; fallback [-0.2861, -0.1890]; 240 cases | [-0.2963, -0.1957] beats; fallback [-0.2963, -0.1957]; 240 cases |
| M3 | 85 | family 12, k = 4, gs held less meridian | [-0.0226, -0.0031] beats; fallback [-0.0226, -0.0031]; 240 cases | [-0.0232, -0.0037] beats; fallback [-0.0232, -0.0037]; 240 cases |
| M3 | 86 | family 12, k = 4, gs held less pymc-marketing | [-0.0138, +0.0003] ties; fallback [-0.0138, +0.0003]; 240 cases | [-0.0136, +0.0005] ties; fallback [-0.0136, +0.0005]; 240 cases |
| M3 | 87 | family 12, k = 4, gs held less orbit | [-0.0245, -0.0031] beats; fallback [-0.0245, -0.0031]; 240 cases | [-0.0246, -0.0034] beats; fallback [-0.0246, -0.0034]; 240 cases |
| M3 | 88 | family 12, k = 4, gs held less meridian tuned | [-0.0536, -0.0180] beats; fallback [-0.0536, -0.0180]; 240 cases | [-0.0575, -0.0205] beats; fallback [-0.0575, -0.0205]; 240 cases |
| M3 | 89 | family 12, k = 4, gs held less robyn | [-0.5726, -0.0396] beats; fallback [-0.5726, -0.0396]; 20 cases | [-1.3029, -0.1310] beats; fallback [-1.3029, -0.1310]; 20 cases |
| M3 | 90 | family 12, k = 4, gs held less robyn tuned | [-0.6172, -0.0509] beats; fallback [-0.6172, -0.0509]; 20 cases | [-1.4109, -0.1415] beats; fallback [-1.4109, -0.1415]; 20 cases |
| M3 | 91 | family 13, k = 0, margin held less status quo | [-0.1008, -0.0549] beats; fallback [-0.1008, -0.0549]; 240 cases | [-0.1005, -0.0548] beats; fallback [-0.1005, -0.0548]; 240 cases |
| M3 | 92 | family 13, k = 0, margin held less equal split | [-0.0255, +0.0144] ties; fallback [-0.0255, +0.0144]; 240 cases | [-0.0253, +0.0143] ties; fallback [-0.0253, +0.0143]; 240 cases |
| M3 | 93 | family 13, k = 0, margin held less meridian | [-0.0299, +0.0094] ties; fallback [-0.0299, +0.0094]; 240 cases | [-0.0297, +0.0094] ties; fallback [-0.0297, +0.0094]; 240 cases |
| M3 | 94 | family 13, k = 0, margin held less pymc-marketing | [-0.3376, -0.2511] beats; fallback [-0.3376, -0.2511]; 240 cases | [-0.3383, -0.2523] beats; fallback [-0.3383, -0.2523]; 240 cases |
| M3 | 95 | family 13, k = 0, margin held less orbit | [-0.3913, -0.2997] beats; fallback [-0.3913, -0.2997]; 240 cases | [-0.3911, -0.3001] beats; fallback [-0.3911, -0.3001]; 240 cases |
| M3 | 96 | family 13, k = 0, margin held less meridian tuned | [-0.0823, -0.0413] beats; fallback [-0.0823, -0.0413]; 240 cases | [-0.0818, -0.0411] beats; fallback [-0.0818, -0.0411]; 240 cases |
| M3 | 97 | family 13, k = 0, margin held less robyn | [-0.2764, -0.0937] beats; fallback [-0.2764, -0.0937]; 20 cases | [-0.2571, -0.0823] beats; fallback [-0.2571, -0.0823]; 20 cases |
| M3 | 98 | family 13, k = 0, margin held less robyn tuned | [-0.4187, -0.1670] beats; fallback [-0.4187, -0.1670]; 20 cases | [-0.4021, -0.1714] beats; fallback [-0.4021, -0.1714]; 20 cases |
| M3 | 99 | family 13, k = 4, gs held less status quo | [-0.1017, -0.0427] beats; fallback [-0.1017, -0.0427]; 240 cases | [-0.1008, -0.0423] beats; fallback [-0.1008, -0.0423]; 240 cases |
| M3 | 100 | family 13, k = 4, gs held less equal split | [-0.0290, +0.0293] ties; fallback [-0.0290, +0.0293]; 240 cases | [-0.0286, +0.0292] ties; fallback [-0.0286, +0.0292]; 240 cases |
| M3 | 101 | family 13, k = 4, gs held less meridian | [-0.0458, -0.0043] beats; fallback [-0.0458, -0.0043]; 240 cases | [-0.0448, -0.0035] beats; fallback [-0.0448, -0.0035]; 240 cases |
| M3 | 102 | family 13, k = 4, gs held less pymc-marketing | [-0.0199, +0.0106] ties; fallback [-0.0199, +0.0106]; 240 cases | [-0.0217, +0.0091] ties; fallback [-0.0217, +0.0091]; 240 cases |
| M3 | 103 | family 13, k = 4, gs held less orbit | [-0.1646, -0.1025] beats; fallback [-0.1646, -0.1025]; 240 cases | [-0.1659, -0.1040] beats; fallback [-0.1659, -0.1040]; 240 cases |
| M3 | 104 | family 13, k = 4, gs held less meridian tuned | [-0.1162, -0.0670] beats; fallback [-0.1162, -0.0670]; 240 cases | [-0.1157, -0.0669] beats; fallback [-0.1157, -0.0669]; 240 cases |
| M3 | 105 | family 13, k = 4, gs held less robyn | [-0.2471, +0.0421] ties; fallback [-0.2471, +0.0421]; 20 cases | [-0.2246, +0.0422] ties; fallback [-0.2246, +0.0422]; 20 cases |
| M3 | 106 | family 13, k = 4, gs held less robyn tuned | [-0.3428, +0.0055] beats; fallback [-0.3428, +0.0055]; 20 cases | [-0.3258, -0.0079] beats; fallback [-0.3258, -0.0079]; 20 cases |
| M3 | 107 | family 17, k = 0, margin held less status quo | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 120 cases | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 60 cases |
| M3 | 108 | family 17, k = 0, margin held less equal split | [-0.1960, -0.1771] beats; fallback [-0.1960, -0.1771]; 120 cases | [-0.1865, -0.1865] beats; fallback [-0.1865, -0.1865]; 60 cases |
| M3 | 109 | family 17, k = 0, margin held less meridian | [-0.5188, -0.4313] beats; fallback [-0.5188, -0.4313]; 120 cases | [-0.5298, -0.4086] beats; fallback [-0.5298, -0.4086]; 60 cases |
| M3 | 110 | family 17, k = 0, margin held less pymc-marketing | [-0.0049, +0.0010] ties; fallback [-0.0049, +0.0010]; 120 cases | [-0.0038, -0.0005] beats; fallback [-0.0038, -0.0005]; 60 cases |
| M3 | 111 | claim | family 17, k = 0, margin held less orbit not compared: the rival failed on most worlds; 0 complete cases, the rival failed 120, the default 0, not compared in curve, line; the status quo for a failed plan: +0.0000 [+0.0000, +0.0000], within; by Hall's reader, the interval Student's | family 17, k = 0, margin held less orbit not compared: the rival failed on most worlds; 0 complete cases, the rival failed 120, the default 0, not compared in curve, line; the status quo for a failed plan: +0.0000 [+0.0000, +0.0000], within; by Hall's reader |
| M3 | 112 | family 17, k = 0, margin held less meridian tuned | [-0.6808, -0.6619] beats; fallback [-0.6808, -0.6619]; 120 cases | [-0.6714, -0.6714] beats; fallback [-0.6714, -0.6714]; 60 cases |
| M3 | 113 | family 17, k = 4, gs held less status quo | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 120 cases | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 60 cases |
| M3 | 114 | family 17, k = 4, gs held less equal split | [-0.1960, -0.1771] beats; fallback [-0.1960, -0.1771]; 120 cases | [-0.1865, -0.1865] beats; fallback [-0.1865, -0.1865]; 60 cases |
| M3 | 115 | family 17, k = 4, gs held less meridian | [-0.0300, -0.0148] beats; fallback [-0.0300, -0.0148]; 120 cases | [-0.0335, -0.0154] beats; fallback [-0.0335, -0.0154]; 60 cases |
| M3 | 116 | family 17, k = 4, gs held less pymc-marketing | [-0.0436, -0.0205] beats; fallback [-0.0436, -0.0205]; 120 cases | [-0.0376, -0.0273] beats; fallback [-0.0376, -0.0273]; 60 cases |
| M3 | 117 | claim | family 17, k = 4, gs held less orbit not compared: the rival failed on most worlds; 0 complete cases, the rival failed 120, the default 0, not compared in curve, line; the status quo for a failed plan: +0.0000 [+0.0000, +0.0000], within; by Hall's reader, the interval Student's | family 17, k = 4, gs held less orbit not compared: the rival failed on most worlds; 0 complete cases, the rival failed 120, the default 0, not compared in curve, line; the status quo for a failed plan: +0.0000 [+0.0000, +0.0000], within; by Hall's reader |
| M3 | 118 | family 17, k = 4, gs held less meridian tuned | [-0.0730, -0.0537] beats; fallback [-0.0730, -0.0537]; 120 cases | [-0.0743, -0.0539] beats; fallback [-0.0743, -0.0539]; 60 cases |
| M3 | 119 | family 18, k = 0, margin held less status quo | [-0.1092, -0.0523] beats; fallback [-0.1092, -0.0523]; 120 cases | [-0.1090, -0.0530] beats; fallback [-0.1090, -0.0530]; 120 cases |
| M3 | 120 | family 18, k = 0, margin held less equal split | [-0.0944, -0.0380] beats; fallback [-0.0944, -0.0380]; 120 cases | [-0.0951, -0.0394] beats; fallback [-0.0951, -0.0394]; 120 cases |
| M3 | 121 | family 18, k = 0, margin held less meridian | [-0.0606, -0.0089] beats; fallback [-0.0606, -0.0089]; 120 cases | [-0.0596, -0.0085] beats; fallback [-0.0596, -0.0085]; 120 cases |
| M3 | 122 | family 18, k = 0, margin held less pymc-marketing | [-0.1258, -0.0501] beats; fallback [-0.1258, -0.0501]; 120 cases | [-0.1266, -0.0518] beats; fallback [-0.1266, -0.0518]; 120 cases |
| M3 | 123 | family 18, k = 0, margin held less orbit | [-0.1136, -0.0397] beats; fallback [-0.1103, -0.0355]; 119 cases | [-0.1155, -0.0422] beats; fallback [-0.1119, -0.0378]; 119 cases |
| M3 | 124 | family 18, k = 0, margin held less meridian tuned | [-0.0856, -0.0352] beats; fallback [-0.0856, -0.0352]; 120 cases | [-0.0849, -0.0352] beats; fallback [-0.0849, -0.0352]; 120 cases |
| M3 | 125 | family 18, k = 4, gs held less status quo | [-0.1867, -0.1284] beats; fallback [-0.1867, -0.1284]; 120 cases | [-0.1870, -0.1295] beats; fallback [-0.1870, -0.1295]; 120 cases |
| M3 | 126 | family 18, k = 4, gs held less equal split | [-0.1741, -0.1119] beats; fallback [-0.1741, -0.1119]; 120 cases | [-0.1754, -0.1139] beats; fallback [-0.1754, -0.1139]; 120 cases |
| M3 | 127 | family 18, k = 4, gs held less meridian | [-0.0914, -0.0547] beats; fallback [-0.0914, -0.0547]; 120 cases | [-0.0910, -0.0548] beats; fallback [-0.0910, -0.0548]; 120 cases |
| M3 | 128 | family 18, k = 4, gs held less pymc-marketing | [+0.0002, +0.0166] loses to; fallback [+0.0002, +0.0166]; 120 cases | [+0.0010, +0.0173] loses to; fallback [+0.0010, +0.0173]; 120 cases |
| M3 | 129 | family 18, k = 4, gs held less orbit | [-0.0794, -0.0408] beats; fallback [-0.0817, -0.0426]; 119 cases | [-0.0798, -0.0417] beats; fallback [-0.0821, -0.0435]; 119 cases |
| M3 | 130 | family 18, k = 4, gs held less meridian tuned | [-0.1097, -0.0651] beats; fallback [-0.1097, -0.0651]; 120 cases | [-0.1098, -0.0658] beats; fallback [-0.1098, -0.0658]; 120 cases |
| M3 | 131 | family 19, k = 0, margin held less status quo | [-0.0601, -0.0210] beats; fallback [-0.0601, -0.0210]; 180 cases | [-0.0604, -0.0217] beats; fallback [-0.0604, -0.0217]; 180 cases |
| M3 | 132 | family 19, k = 0, margin held less equal split | [-0.0437, +0.0041] ties; fallback [-0.0437, +0.0041]; 180 cases | [-0.0438, +0.0036] ties; fallback [-0.0438, +0.0036]; 180 cases |
| M3 | 133 | claim | family 19, k = 0, margin held less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.0406 [-0.0601, -0.0210], within; by Hall's reader, the interval Student's | family 19, k = 0, margin held less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.0406 [-0.0604, -0.0217], within; by Hall's reader |
| M3 | 134 | family 19, k = 0, margin held less pymc-marketing | [-0.0773, -0.0080] beats; fallback [-0.0773, -0.0080]; 180 cases | [-0.0773, -0.0087] beats; fallback [-0.0773, -0.0087]; 180 cases |
| M3 | 135 | family 19, k = 0, margin held less orbit | [-0.1178, -0.0301] beats; fallback [-0.1178, -0.0301]; 180 cases | [-0.1182, -0.0313] beats; fallback [-0.1182, -0.0313]; 180 cases |
| M3 | 136 | claim | family 19, k = 0, margin held less meridian tuned not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.0406 [-0.0601, -0.0210], within; on its cap, 60 worlds an environment; by Hall's reader, the interval Student's | family 19, k = 0, margin held less meridian tuned not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.0406 [-0.0604, -0.0217], within; on its cap, 60 worlds an environment; by Hall's reader |
| M3 | 137 | family 19, k = 4, gs held less status quo | [-0.1982, -0.1453] beats; fallback [-0.1982, -0.1453]; 180 cases | [-0.1988, -0.1463] beats; fallback [-0.1988, -0.1463]; 180 cases |
| M3 | 138 | family 19, k = 4, gs held less equal split | [-0.1794, -0.1225] beats; fallback [-0.1794, -0.1225]; 180 cases | [-0.1804, -0.1239] beats; fallback [-0.1804, -0.1239]; 180 cases |
| M3 | 139 | claim | family 19, k = 4, gs held less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.1717 [-0.1982, -0.1453], within; by Hall's reader, the interval Student's | family 19, k = 4, gs held less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.1717 [-0.1988, -0.1463], within; by Hall's reader |
| M3 | 140 | family 19, k = 4, gs held less pymc-marketing | [-0.0654, -0.0297] beats; fallback [-0.0654, -0.0297]; 180 cases | [-0.0667, -0.0311] beats; fallback [-0.0667, -0.0311]; 180 cases |
| M3 | 141 | family 19, k = 4, gs held less orbit | [-0.0748, -0.0315] beats; fallback [-0.0748, -0.0315]; 180 cases | [-0.0759, -0.0328] beats; fallback [-0.0759, -0.0328]; 180 cases |
| M3 | 142 | claim | family 19, k = 4, gs held less meridian tuned not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.1717 [-0.1982, -0.1453], within; on its cap, 60 worlds an environment; by Hall's reader, the interval Student's | family 19, k = 4, gs held less meridian tuned not compared: the rival failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.1717 [-0.1988, -0.1463], within; on its cap, 60 worlds an environment; by Hall's reader |
| M3 | 143 | family 2, k = 0, margin held less status quo | [-0.1138, -0.0661] beats; fallback [-0.1138, -0.0661]; 240 cases | [-0.1141, -0.0667] beats; fallback [-0.1141, -0.0667]; 240 cases |
| M3 | 144 | family 2, k = 0, margin held less equal split | [-0.1118, -0.0597] beats; fallback [-0.1118, -0.0597]; 240 cases | [-0.1124, -0.0607] beats; fallback [-0.1124, -0.0607]; 240 cases |
| M3 | 145 | family 2, k = 0, margin held less meridian | [-0.0688, -0.0186] beats; fallback [-0.0688, -0.0186]; 240 cases | [-0.0692, -0.0193] beats; fallback [-0.0692, -0.0193]; 240 cases |
| M3 | 146 | family 2, k = 0, margin held less pymc-marketing | [-0.1458, -0.0792] beats; fallback [-0.1458, -0.0792]; 240 cases | [-0.1464, -0.0802] beats; fallback [-0.1464, -0.0802]; 240 cases |
| M3 | 147 | family 2, k = 0, margin held less orbit | [-0.1364, -0.0627] beats; fallback [-0.1364, -0.0627]; 240 cases | [-0.1371, -0.0639] beats; fallback [-0.1371, -0.0639]; 240 cases |
| M3 | 148 | family 2, k = 0, margin held less meridian tuned | [-0.0927, -0.0473] beats; fallback [-0.0927, -0.0473]; 240 cases | [-0.0928, -0.0478] beats; fallback [-0.0928, -0.0478]; 240 cases |
| M3 | 149 | family 2, k = 4, gs held less status quo | [-0.1934, -0.1475] beats; fallback [-0.1934, -0.1475]; 240 cases | [-0.1940, -0.1483] beats; fallback [-0.1940, -0.1483]; 240 cases |
| M3 | 150 | family 2, k = 4, gs held less equal split | [-0.1911, -0.1415] beats; fallback [-0.1911, -0.1415]; 240 cases | [-0.1918, -0.1424] beats; fallback [-0.1918, -0.1424]; 240 cases |
| M3 | 151 | family 2, k = 4, gs held less meridian | [-0.0817, -0.0542] beats; fallback [-0.0817, -0.0542]; 240 cases | [-0.0818, -0.0545] beats; fallback [-0.0818, -0.0545]; 240 cases |
| M3 | 152 | family 2, k = 4, gs held less pymc-marketing | [-0.0026, +0.0130] ties; fallback [-0.0026, +0.0130]; 240 cases | [-0.0022, +0.0133] ties; fallback [-0.0022, +0.0133]; 240 cases |
| M3 | 153 | family 2, k = 4, gs held less orbit | [-0.0510, -0.0205] beats; fallback [-0.0510, -0.0205]; 240 cases | [-0.0516, -0.0212] beats; fallback [-0.0516, -0.0212]; 240 cases |
| M3 | 154 | family 2, k = 4, gs held less meridian tuned | [-0.1006, -0.0673] beats; fallback [-0.1006, -0.0673]; 240 cases | [-0.1011, -0.0679] beats; fallback [-0.1011, -0.0679]; 240 cases |
| M3 | 155 | family 20, k = 0, margin held less status quo | [-0.0765, -0.0314] beats; fallback [-0.0765, -0.0314]; 180 cases | [-0.0763, -0.0317] beats; fallback [-0.0763, -0.0317]; 180 cases |
| M3 | 156 | family 20, k = 0, margin held less equal split | [-0.0909, -0.0328] beats; fallback [-0.0909, -0.0328]; 180 cases | [-0.0918, -0.0342] beats; fallback [-0.0918, -0.0342]; 180 cases |
| M3 | 157 | family 20, k = 0, margin held less meridian | [-0.0455, -0.0036] beats; fallback [-0.0455, -0.0036]; 180 cases | [-0.0452, -0.0037] beats; fallback [-0.0452, -0.0037]; 180 cases |
| M3 | 158 | family 20, k = 0, margin held less pymc-marketing | [-0.0893, -0.0182] beats; fallback [-0.0893, -0.0182]; 180 cases | [-0.0899, -0.0194] beats; fallback [-0.0899, -0.0194]; 180 cases |
| M3 | 159 | family 20, k = 0, margin held less orbit | [-0.0832, -0.0120] beats; fallback [-0.0832, -0.0120]; 180 cases | [-0.0835, -0.0130] beats; fallback [-0.0835, -0.0130]; 180 cases |
| M3 | 160 | family 20, k = 0, margin held less meridian tuned | [-0.0768, -0.0100] beats; fallback [-0.0768, -0.0100]; 180 cases | [-0.0773, -0.0112] beats; fallback [-0.0773, -0.0112]; 180 cases |
| M3 | 161 | family 20, k = 4, gs held less status quo | [-0.1926, -0.1464] beats; fallback [-0.1926, -0.1464]; 180 cases | [-0.1930, -0.1472] beats; fallback [-0.1930, -0.1472]; 180 cases |
| M3 | 162 | family 20, k = 4, gs held less equal split | [-0.2073, -0.1476] beats; fallback [-0.2073, -0.1476]; 180 cases | [-0.2086, -0.1492] beats; fallback [-0.2086, -0.1492]; 180 cases |
| M3 | 163 | family 20, k = 4, gs held less meridian | [-0.1007, -0.0676] beats; fallback [-0.1007, -0.0676]; 180 cases | [-0.1008, -0.0681] beats; fallback [-0.1008, -0.0681]; 180 cases |
| M3 | 164 | family 20, k = 4, gs held less pymc-marketing | [-0.0082, +0.0124] ties; fallback [-0.0082, +0.0124]; 180 cases | [-0.0072, +0.0135] ties; fallback [-0.0072, +0.0135]; 180 cases |
| M3 | 165 | family 20, k = 4, gs held less orbit | [-0.0771, -0.0403] beats; fallback [-0.0771, -0.0403]; 180 cases | [-0.0779, -0.0413] beats; fallback [-0.0779, -0.0413]; 180 cases |
| M3 | 166 | family 20, k = 4, gs held less meridian tuned | [-0.0806, -0.0505] beats; fallback [-0.0806, -0.0505]; 180 cases | [-0.0805, -0.0508] beats; fallback [-0.0805, -0.0508]; 180 cases |
| M3 | 167 | family 3, k = 0, margin held less status quo | [-0.0798, -0.0378] beats; fallback [-0.0798, -0.0378]; 270 cases | [-0.0798, -0.0380] beats; fallback [-0.0798, -0.0380]; 270 cases |
| M3 | 168 | family 3, k = 0, margin held less equal split | [-0.0635, -0.0212] beats; fallback [-0.0635, -0.0212]; 270 cases | [-0.0640, -0.0219] beats; fallback [-0.0640, -0.0219]; 270 cases |
| M3 | 169 | family 3, k = 0, margin held less meridian | [-0.0402, -0.0020] beats; fallback [-0.0402, -0.0020]; 270 cases | [-0.0402, -0.0023] beats; fallback [-0.0402, -0.0023]; 270 cases |
| M3 | 170 | family 3, k = 0, margin held less pymc-marketing | [-0.1352, -0.0650] beats; fallback [-0.1352, -0.0650]; 270 cases | [-0.1350, -0.0653] beats; fallback [-0.1350, -0.0653]; 270 cases |
| M3 | 171 | family 3, k = 0, margin held less orbit | [-0.1373, -0.0680] beats; fallback [-0.1373, -0.0680]; 270 cases | [-0.1375, -0.0686] beats; fallback [-0.1375, -0.0686]; 270 cases |
| M3 | 172 | family 3, k = 0, margin held less meridian tuned | [-0.0622, -0.0218] beats; fallback [-0.0622, -0.0218]; 270 cases | [-0.0619, -0.0217] beats; fallback [-0.0619, -0.0217]; 270 cases |
| M3 | 173 | family 3, k = 4, gs held less status quo | [-0.2010, -0.1611] beats; fallback [-0.2010, -0.1611]; 270 cases | [-0.2014, -0.1617] beats; fallback [-0.2014, -0.1617]; 270 cases |
| M3 | 174 | family 3, k = 4, gs held less equal split | [-0.1876, -0.1416] beats; fallback [-0.1876, -0.1416]; 270 cases | [-0.1889, -0.1429] beats; fallback [-0.1889, -0.1429]; 270 cases |
| M3 | 175 | family 3, k = 4, gs held less meridian | [-0.0934, -0.0697] beats; fallback [-0.0934, -0.0697]; 270 cases | [-0.0934, -0.0698] beats; fallback [-0.0934, -0.0698]; 270 cases |
| M3 | 176 | family 3, k = 4, gs held less pymc-marketing | [+0.0030, +0.0127] loses to; fallback [+0.0030, +0.0127]; 270 cases | [+0.0034, +0.0130] loses to; fallback [+0.0034, +0.0130]; 270 cases |
| M3 | 177 | family 3, k = 4, gs held less orbit | [-0.0806, -0.0489] beats; fallback [-0.0806, -0.0489]; 270 cases | [-0.0805, -0.0490] beats; fallback [-0.0805, -0.0490]; 270 cases |
| M3 | 178 | family 3, k = 4, gs held less meridian tuned | [-0.1081, -0.0792] beats; fallback [-0.1081, -0.0792]; 270 cases | [-0.1083, -0.0796] beats; fallback [-0.1083, -0.0796]; 270 cases |
| M3 | 179 | family 5, k = 0, margin held less status quo | [-0.0996, -0.0551] beats; fallback [-0.0996, -0.0551]; 240 cases | [-0.0996, -0.0555] beats; fallback [-0.0996, -0.0555]; 240 cases |
| M3 | 180 | family 5, k = 0, margin held less equal split | [-0.0863, -0.0454] beats; fallback [-0.0863, -0.0454]; 240 cases | [-0.0869, -0.0462] beats; fallback [-0.0869, -0.0462]; 240 cases |
| M3 | 181 | family 5, k = 0, margin held less meridian | [-0.0617, -0.0225] beats; fallback [-0.0617, -0.0225]; 240 cases | [-0.0616, -0.0227] beats; fallback [-0.0616, -0.0227]; 240 cases |
| M3 | 182 | family 5, k = 0, margin held less pymc-marketing | [-0.1435, -0.0743] beats; fallback [-0.1435, -0.0743]; 240 cases | [-0.1431, -0.0743] beats; fallback [-0.1431, -0.0743]; 240 cases |
| M3 | 183 | family 5, k = 0, margin held less orbit | [-0.1721, -0.1042] beats; fallback [-0.1721, -0.1042]; 240 cases | [-0.1721, -0.1046] beats; fallback [-0.1721, -0.1046]; 240 cases |
| M3 | 184 | family 5, k = 0, margin held less meridian tuned | [-0.0781, -0.0383] beats; fallback [-0.0781, -0.0383]; 240 cases | [-0.0777, -0.0381] beats; fallback [-0.0777, -0.0381]; 240 cases |
| M3 | 185 | family 5, k = 4, gs held less status quo | [-0.1790, -0.1370] beats; fallback [-0.1790, -0.1370]; 240 cases | [-0.1789, -0.1372] beats; fallback [-0.1789, -0.1372]; 240 cases |
| M3 | 186 | family 5, k = 4, gs held less equal split | [-0.1717, -0.1212] beats; fallback [-0.1717, -0.1212]; 240 cases | [-0.1722, -0.1220] beats; fallback [-0.1722, -0.1220]; 240 cases |
| M3 | 187 | family 5, k = 4, gs held less meridian | [-0.0834, -0.0545] beats; fallback [-0.0834, -0.0545]; 240 cases | [-0.0830, -0.0542] beats; fallback [-0.0830, -0.0542]; 240 cases |
| M3 | 188 | family 5, k = 4, gs held less pymc-marketing | [+0.0104, +0.0305] loses to; fallback [+0.0104, +0.0305]; 240 cases | [+0.0116, +0.0320] loses to; fallback [+0.0116, +0.0320]; 240 cases |
| M3 | 189 | family 5, k = 4, gs held less orbit | [-0.0752, -0.0362] beats; fallback [-0.0752, -0.0362]; 240 cases | [-0.0757, -0.0368] beats; fallback [-0.0757, -0.0368]; 240 cases |
| M3 | 190 | family 5, k = 4, gs held less meridian tuned | [-0.0988, -0.0653] beats; fallback [-0.0988, -0.0653]; 240 cases | [-0.0986, -0.0654] beats; fallback [-0.0986, -0.0654]; 240 cases |
| M3 | 191 | family 8, k = 0, geo eb less status quo | [-0.0820, -0.0713] beats; fallback [-0.0820, -0.0713]; 240 cases | [-0.0821, -0.0715] beats; fallback [-0.0821, -0.0715]; 240 cases |
| M3 | 192 | family 8, k = 0, geo eb less equal split | [-0.0454, -0.0371] beats; fallback [-0.0454, -0.0371]; 240 cases | [-0.0456, -0.0373] beats; fallback [-0.0456, -0.0373]; 240 cases |
| M3 | 193 | family 8, k = 0, geo eb less meridian | [-0.0463, -0.0394] beats; fallback [-0.0463, -0.0394]; 240 cases | [-0.0464, -0.0395] beats; fallback [-0.0464, -0.0395]; 240 cases |
| M3 | 194 | family 8, k = 0, geo eb less pymc-marketing | [-0.0097, -0.0059] beats; fallback [-0.0116, -0.0069]; 235 cases | [-0.0097, -0.0059] beats; fallback [-0.0117, -0.0071]; 235 cases |
| M3 | 195 | family 8, k = 0, geo eb less orbit | [-0.0725, -0.0626] beats; fallback [-0.0725, -0.0626]; 240 cases | [-0.0726, -0.0627] beats; fallback [-0.0726, -0.0627]; 240 cases |
| M3 | 196 | family 8, k = 0, geo eb less meridian tuned | [-0.0603, -0.0509] beats; fallback [-0.0603, -0.0509]; 240 cases | [-0.0606, -0.0512] beats; fallback [-0.0606, -0.0512]; 240 cases |
| M3 | 197 | family 8, k = 4, geo eb less status quo | [-0.0821, -0.0715] beats; fallback [-0.0821, -0.0715]; 240 cases | [-0.0822, -0.0717] beats; fallback [-0.0822, -0.0717]; 240 cases |
| M3 | 198 | family 8, k = 4, geo eb less equal split | [-0.0456, -0.0373] beats; fallback [-0.0456, -0.0373]; 240 cases | [-0.0457, -0.0375] beats; fallback [-0.0457, -0.0375]; 240 cases |
| M3 | 199 | family 8, k = 4, geo eb less meridian | [-0.0477, -0.0409] beats; fallback [-0.0477, -0.0409]; 240 cases | [-0.0478, -0.0411] beats; fallback [-0.0478, -0.0411]; 240 cases |
| M3 | 200 | family 8, k = 4, geo eb less pymc-marketing | [-0.0102, -0.0065] beats; fallback [-0.0126, -0.0077]; 234 cases | [-0.0102, -0.0065] beats; fallback [-0.0129, -0.0079]; 234 cases |
| M3 | 201 | family 8, k = 4, geo eb less orbit | [-0.0602, -0.0515] beats; fallback [-0.0602, -0.0515]; 240 cases | [-0.0604, -0.0517] beats; fallback [-0.0604, -0.0517]; 240 cases |
| M3 | 202 | family 8, k = 4, geo eb less meridian tuned | [-0.0600, -0.0508] beats; fallback [-0.0600, -0.0508]; 240 cases | [-0.0604, -0.0511] beats; fallback [-0.0604, -0.0511]; 240 cases |
| M3 | 203 | family 9, k = 0, geo eb less status quo | [-0.1222, -0.1023] beats; fallback [-0.1222, -0.1023]; 240 cases | [-0.1232, -0.1031] beats; fallback [-0.1232, -0.1031]; 240 cases |
| M3 | 204 | family 9, k = 0, geo eb less equal split | [-0.0602, -0.0461] beats; fallback [-0.0602, -0.0461]; 240 cases | [-0.0607, -0.0466] beats; fallback [-0.0607, -0.0466]; 240 cases |
| M3 | 205 | family 9, k = 0, geo eb less meridian | [-0.0543, -0.0416] beats; fallback [-0.0543, -0.0416]; 240 cases | [-0.0544, -0.0418] beats; fallback [-0.0544, -0.0418]; 240 cases |
| M3 | 206 | family 9, k = 0, geo eb less pymc-marketing | [-0.0032, +0.0035] ties; fallback [-0.0118, +0.0006]; 233 cases | [-0.0031, +0.0036] ties; fallback [-0.0151, -0.0007]; 233 cases |
| M3 | 207 | family 9, k = 0, geo eb less orbit | [-0.0633, -0.0501] beats; fallback [-0.0633, -0.0501]; 240 cases | [-0.0632, -0.0501] beats; fallback [-0.0632, -0.0501]; 240 cases |
| M3 | 208 | family 9, k = 0, geo eb less meridian tuned | [-0.0739, -0.0590] beats; fallback [-0.0739, -0.0590]; 240 cases | [-0.0741, -0.0593] beats; fallback [-0.0741, -0.0593]; 240 cases |
| M3 | 209 | family 9, k = 0, geo eb less robyn | [-0.0527, -0.0186] beats; fallback [-0.0527, -0.0186]; 40 cases | [-0.0506, -0.0174] beats; fallback [-0.0506, -0.0174]; 40 cases |
| M3 | 210 | family 9, k = 0, geo eb less robyn tuned | [-0.0591, -0.0211] beats; fallback [-0.0591, -0.0211]; 40 cases | [-0.0569, -0.0200] beats; fallback [-0.0569, -0.0200]; 40 cases |
| M3 | 211 | family 9, k = 4, geo eb less status quo | [-0.1164, -0.0958] beats; fallback [-0.1164, -0.0958]; 240 cases | [-0.1173, -0.0966] beats; fallback [-0.1173, -0.0966]; 240 cases |
| M3 | 212 | family 9, k = 4, geo eb less equal split | [-0.0541, -0.0399] beats; fallback [-0.0541, -0.0399]; 240 cases | [-0.0545, -0.0404] beats; fallback [-0.0545, -0.0404]; 240 cases |
| M3 | 213 | family 9, k = 4, geo eb less meridian | [-0.0505, -0.0379] beats; fallback [-0.0505, -0.0379]; 240 cases | [-0.0508, -0.0382] beats; fallback [-0.0508, -0.0382]; 240 cases |
| M3 | 214 | family 9, k = 4, geo eb less pymc-marketing | [+0.0016, +0.0087] loses to; fallback [-0.0022, +0.0064]; 234 cases | [+0.0017, +0.0088] loses to; fallback [-0.0024, +0.0062]; 234 cases |
| M3 | 215 | family 9, k = 4, geo eb less orbit | [-0.0707, -0.0519] beats; fallback [-0.0707, -0.0519]; 240 cases | [-0.0722, -0.0530] beats; fallback [-0.0722, -0.0530]; 240 cases |
| M3 | 216 | family 9, k = 4, geo eb less meridian tuned | [-0.0779, -0.0595] beats; fallback [-0.0779, -0.0595]; 240 cases | [-0.0795, -0.0607] beats; fallback [-0.0795, -0.0607]; 240 cases |
| M3 | 217 | family 9, k = 4, geo eb less robyn | [-0.0980, -0.0502] beats; fallback [-0.0980, -0.0502]; 40 cases | [-0.0991, -0.0529] beats; fallback [-0.0991, -0.0529]; 40 cases |
| M3 | 218 | family 9, k = 4, geo eb less robyn tuned | [-0.1177, -0.0570] beats; fallback [-0.1177, -0.0570]; 40 cases | [-0.1199, -0.0608] beats; fallback [-0.1199, -0.0608]; 40 cases |
| M3 | 219 | family 7, k = 0, margin held less status quo | [-0.0991, -0.0515] beats; fallback [-0.0987, -0.0512]; 239 cases | [-0.0993, -0.0520] beats; fallback [-0.0989, -0.0517]; 239 cases |
| M3 | 220 | family 7, k = 0, margin held less equal split | [-0.0630, -0.0225] beats; fallback [-0.0642, -0.0236]; 239 cases | [-0.0635, -0.0232] beats; fallback [-0.0646, -0.0243]; 239 cases |
| M3 | 221 | family 7, k = 0, margin held less meridian | [-0.0664, -0.0242] beats; fallback [-0.0659, -0.0239]; 239 cases | [-0.0665, -0.0247] beats; fallback [-0.0660, -0.0243]; 239 cases |
| M3 | 222 | family 7, k = 0, margin held less pymc-marketing | [-0.1439, -0.0731] beats; fallback [-0.1441, -0.0735]; 239 cases | [-0.1447, -0.0743] beats; fallback [-0.1448, -0.0747]; 239 cases |
| M3 | 223 | family 7, k = 0, margin held less orbit | [-0.1631, -0.0914] beats; fallback [-0.1634, -0.0919]; 239 cases | [-0.1641, -0.0928] beats; fallback [-0.1643, -0.0933]; 239 cases |
| M3 | 224 | family 7, k = 0, margin held less meridian tuned | [-0.0714, -0.0342] beats; fallback [-0.0715, -0.0345]; 239 cases | [-0.0715, -0.0345] beats; fallback [-0.0716, -0.0348]; 239 cases |
| M3 | 225 | family 7, k = 1, gs held less status quo | [-0.1770, -0.1287] beats; fallback [-0.1770, -0.1287]; 240 cases | [-0.1774, -0.1294] beats; fallback [-0.1774, -0.1294]; 240 cases |
| M3 | 226 | family 7, k = 1, gs held less equal split | [-0.1474, -0.0961] beats; fallback [-0.1474, -0.0961]; 240 cases | [-0.1483, -0.0973] beats; fallback [-0.1483, -0.0973]; 240 cases |
| M3 | 227 | family 7, k = 1, gs held less meridian | [-0.0776, -0.0457] beats; fallback [-0.0776, -0.0457]; 240 cases | [-0.0777, -0.0460] beats; fallback [-0.0777, -0.0460]; 240 cases |
| M3 | 228 | family 7, k = 1, gs held less pymc-marketing | [-0.0204, +0.0060] ties; fallback [-0.0204, +0.0060]; 240 cases | [-0.0206, +0.0057] ties; fallback [-0.0206, +0.0057]; 240 cases |
| M3 | 229 | family 7, k = 1, gs held less orbit | [-0.0523, -0.0191] beats; fallback [-0.0523, -0.0191]; 240 cases | [-0.0528, -0.0198] beats; fallback [-0.0528, -0.0198]; 240 cases |
| M3 | 230 | family 7, k = 1, gs held less meridian tuned | [-0.0923, -0.0555] beats; fallback [-0.0923, -0.0555]; 240 cases | [-0.0923, -0.0558] beats; fallback [-0.0923, -0.0558]; 240 cases |
| M3 | 271 | claim | losses by Holm's step-down at familywise 0.025 over 88 comparisons: family 3 k 4 pymc-marketing, family 5 k 4 pymc-marketing | losses by Holm's step-down at familywise 0.025 over the 83 claimed comparisons, the 5 not claimed left out: family 3 k 4 pymc-marketing, family 5 k 4 pymc-marketing |
| M3 | 288 | secondary | family 17, k = 0, margin held less dlm cvar 0.1: +0.0000 [-0.0000, +0.0001] on 120 complete cases; dlm cvar 0.1 failed 0, margin held 0 | family 17, k = 0, margin held less dlm cvar 0.1: +0.0000 [-0.0000, +0.0001] on 60 complete cases; dlm cvar 0.1 failed 0, margin held 0; 60 cases each a seed's worlds at their mean |
| M3 | 298 | recorded | reported regardless, outside the claim and Holm's list: each recorded arm less every rival, and the default above rung 0 less stacked, regret per euro on the complete cases, unadjusted | reported regardless, outside the claim and Holm's list: each recorded arm less every rival, and the default above rung 0 less stacked, regret per euro on the complete cases, each by its paired 95 % Student-t interval and that interval's sign, whatever reader the claim reads, unadjusted |
| M3 | 1347 | family 17, k = 0, margin less status quo | [+0.3945, +0.4895] loses to; 120 cases | [+0.4420, +0.4420] loses to; 60 cases |
| M3 | 1348 | family 17, k = 0, margin less equal split | [+0.1986, +0.3124] loses to; 120 cases | [+0.2555, +0.2555] loses to; 60 cases |
| M3 | 1349 | family 17, k = 0, margin less meridian | [-0.0948, +0.0287] ties; 120 cases | [-0.0946, +0.0285] ties; 60 cases |
| M3 | 1350 | family 17, k = 0, margin less pymc-marketing | [+0.3917, +0.4884] loses to; 120 cases | [+0.4383, +0.4417] loses to; 60 cases |
| M3 | 1352 | family 17, k = 0, margin less meridian tuned | [-0.2674, -0.1913] beats; 120 cases | [-0.2294, -0.2294] beats; 60 cases |
| M3 | 1353 | family 17, k = 0, margin guarded less status quo | [+0.3945, +0.4895] loses to; 120 cases | [+0.4420, +0.4420] loses to; 60 cases |
| M3 | 1354 | family 17, k = 0, margin guarded less equal split | [+0.1986, +0.3124] loses to; 120 cases | [+0.2555, +0.2555] loses to; 60 cases |
| M3 | 1355 | family 17, k = 0, margin guarded less meridian | [-0.0948, +0.0287] ties; 120 cases | [-0.0946, +0.0285] ties; 60 cases |
| M3 | 1356 | family 17, k = 0, margin guarded less pymc-marketing | [+0.3917, +0.4884] loses to; 120 cases | [+0.4383, +0.4417] loses to; 60 cases |
| M3 | 1358 | family 17, k = 0, margin guarded less meridian tuned | [-0.2674, -0.1913] beats; 120 cases | [-0.2294, -0.2294] beats; 60 cases |
| M3 | 1359 | family 17, k = 0, margin ranged less status quo | [+0.0221, +0.0456] loses to; 120 cases | [+0.0293, +0.0384] loses to; 60 cases |
| M3 | 1360 | family 17, k = 0, margin ranged less equal split | [-0.1735, -0.1318] beats; 120 cases | [-0.1572, -0.1481] beats; 60 cases |
| M3 | 1361 | family 17, k = 0, margin ranged less meridian | [-0.4856, -0.3968] beats; 120 cases | [-0.5030, -0.3794] beats; 60 cases |
| M3 | 1362 | family 17, k = 0, margin ranged less pymc-marketing | [+0.0191, +0.0446] loses to; 120 cases | [+0.0268, +0.0369] loses to; 60 cases |
| M3 | 1364 | family 17, k = 0, margin ranged less meridian tuned | [-0.6420, -0.6331] beats; 120 cases | [-0.6421, -0.6330] beats; 60 cases |
| M3 | 1365 | family 17, k = 0, margin curved less status quo | [+0.0221, +0.0456] loses to; 120 cases | [+0.0293, +0.0384] loses to; 60 cases |
| M3 | 1366 | family 17, k = 0, margin curved less equal split | [-0.1735, -0.1318] beats; 120 cases | [-0.1572, -0.1481] beats; 60 cases |
| M3 | 1367 | family 17, k = 0, margin curved less meridian | [-0.4856, -0.3968] beats; 120 cases | [-0.5030, -0.3794] beats; 60 cases |
| M3 | 1368 | family 17, k = 0, margin curved less pymc-marketing | [+0.0191, +0.0446] loses to; 120 cases | [+0.0268, +0.0369] loses to; 60 cases |
| M3 | 1370 | family 17, k = 0, margin curved less meridian tuned | [-0.6420, -0.6331] beats; 120 cases | [-0.6421, -0.6330] beats; 60 cases |
| M3 | 1371 | family 17, k = 0, margin curved noise less status quo | [+0.0523, +0.1215] loses to; 120 cases | [+0.0403, +0.1335] loses to; 60 cases |
| M3 | 1372 | family 17, k = 0, margin curved noise less equal split | [-0.1380, -0.0613] beats; 120 cases | [-0.1462, -0.0530] beats; 60 cases |
| M3 | 1373 | family 17, k = 0, margin curved noise less meridian | [-0.4366, -0.3398] beats; 120 cases | [-0.4556, -0.3208] beats; 60 cases |
| M3 | 1374 | family 17, k = 0, margin curved noise less pymc-marketing | [+0.0501, +0.1197] loses to; 120 cases | [+0.0385, +0.1313] loses to; 60 cases |
| M3 | 1376 | family 17, k = 0, margin curved noise less meridian tuned | [-0.6177, -0.5513] beats; 120 cases | [-0.6311, -0.5379] beats; 60 cases |
| M3 | 1377 | family 17, k = 0, dlm plug-in less status quo | [-0.0034, +0.0050] ties; 120 cases | [-0.0037, +0.0053] ties; 60 cases |
| M3 | 1378 | family 17, k = 0, dlm plug-in less equal split | [-0.1959, -0.1755] beats; 120 cases | [-0.1902, -0.1812] beats; 60 cases |
| M3 | 1379 | family 17, k = 0, dlm plug-in less meridian | [-0.5182, -0.4303] beats; 120 cases | [-0.5357, -0.4128] beats; 60 cases |
| M3 | 1380 | family 17, k = 0, dlm plug-in less pymc-marketing | [-0.0054, +0.0030] ties; 120 cases | [-0.0059, +0.0035] ties; 60 cases |
| M3 | 1382 | family 17, k = 0, dlm plug-in less meridian tuned | [-0.6810, -0.6601] beats; 120 cases | [-0.6751, -0.6661] beats; 60 cases |
| M3 | 1383 | family 17, k = 0, dlm mixture less status quo | [-0.0040, +0.0036] ties; 120 cases | [-0.0030, +0.0025] ties; 60 cases |
| M3 | 1384 | family 17, k = 0, dlm mixture less equal split | [-0.1987, -0.1748] beats; 120 cases | [-0.1895, -0.1840] beats; 60 cases |
| M3 | 1385 | family 17, k = 0, dlm mixture less meridian | [-0.5191, -0.4315] beats; 120 cases | [-0.5369, -0.4137] beats; 60 cases |
| M3 | 1386 | family 17, k = 0, dlm mixture less pymc-marketing | [-0.0064, +0.0020] ties; 120 cases | [-0.0057, +0.0012] ties; 60 cases |
| M3 | 1388 | family 17, k = 0, dlm mixture less meridian tuned | [-0.6797, -0.6636] beats; 120 cases | [-0.6744, -0.6689] beats; 60 cases |
| M3 | 1389 | family 17, k = 0, dlm cvar 0.1 less status quo | [-0.0001, +0.0000] ties; 120 cases | [-0.0001, +0.0000] ties; 60 cases |
| M3 | 1390 | family 17, k = 0, dlm cvar 0.1 less equal split | [-0.1960, -0.1771] beats; 120 cases | [-0.1866, -0.1865] beats; 60 cases |
| M3 | 1391 | family 17, k = 0, dlm cvar 0.1 less meridian | [-0.5188, -0.4313] beats; 120 cases | [-0.5366, -0.4136] beats; 60 cases |
| M3 | 1392 | family 17, k = 0, dlm cvar 0.1 less pymc-marketing | [-0.0050, +0.0009] ties; 120 cases | [-0.0037, -0.0003] beats; 60 cases |
| M3 | 1394 | family 17, k = 0, dlm cvar 0.1 less meridian tuned | [-0.6809, -0.6620] beats; 120 cases | [-0.6715, -0.6714] beats; 60 cases |
| M3 | 1395 | family 17, k = 0, dlm cvar 0.1 vs equal less status quo | [+0.0276, +0.0461] loses to; 120 cases | [+0.0267, +0.0471] loses to; 60 cases |
| M3 | 1396 | family 17, k = 0, dlm cvar 0.1 vs equal less equal split | [-0.1584, -0.1409] beats; 120 cases | [-0.1599, -0.1394] beats; 60 cases |
| M3 | 1397 | family 17, k = 0, dlm cvar 0.1 vs equal less meridian | [-0.4823, -0.3941] beats; 120 cases | [-0.4989, -0.3775] beats; 60 cases |
| M3 | 1398 | family 17, k = 0, dlm cvar 0.1 vs equal less pymc-marketing | [+0.0262, +0.0435] loses to; 120 cases | [+0.0249, +0.0448] loses to; 60 cases |
| M3 | 1400 | family 17, k = 0, dlm cvar 0.1 vs equal less meridian tuned | [-0.6510, -0.6180] beats; 120 cases | [-0.6447, -0.6243] beats; 60 cases |
| M3 | 1401 | family 17, k = 0, ridge less status quo | [+0.0505, +0.0980] loses to; 120 cases | [+0.0464, +0.1021] loses to; 60 cases |
| M3 | 1402 | family 17, k = 0, ridge less equal split | [-0.1392, -0.0853] beats; 120 cases | [-0.1401, -0.0844] beats; 60 cases |
| M3 | 1403 | family 17, k = 0, ridge less meridian | [-0.4503, -0.3513] beats; 120 cases | [-0.4689, -0.3327] beats; 60 cases |
| M3 | 1404 | family 17, k = 0, ridge less pymc-marketing | [+0.0486, +0.0959] loses to; 120 cases | [+0.0450, +0.0995] loses to; 60 cases |
| M3 | 1406 | family 17, k = 0, ridge less meridian tuned | [-0.6212, -0.5731] beats; 120 cases | [-0.6250, -0.5693] beats; 60 cases |
| M3 | 1407 | family 17, k = 0, chc less status quo | [+0.0025, +0.0152] loses to; 120 cases | [+0.0035, +0.0141] loses to; 60 cases |
| M3 | 1408 | family 17, k = 0, chc less equal split | [-0.1883, -0.1671] beats; 120 cases | [-0.1830, -0.1724] beats; 60 cases |
| M3 | 1409 | family 17, k = 0, chc less meridian | [-0.5107, -0.4218] beats; 120 cases | [-0.5279, -0.4046] beats; 60 cases |
| M3 | 1410 | family 17, k = 0, chc less pymc-marketing | [+0.0010, +0.0127] loses to; 120 cases | [+0.0015, +0.0121] loses to; 60 cases |
| M3 | 1412 | family 17, k = 0, chc less meridian tuned | [-0.6747, -0.6505] beats; 120 cases | [-0.6679, -0.6573] beats; 60 cases |
| M3 | 1413 | family 17, k = 0, chc cvar 0.1 vs equal less status quo | [+0.0166, +0.0315] loses to; 120 cases | [+0.0173, +0.0307] loses to; 60 cases |
| M3 | 1414 | family 17, k = 0, chc cvar 0.1 vs equal less equal split | [-0.1712, -0.1537] beats; 120 cases | [-0.1692, -0.1558] beats; 60 cases |
| M3 | 1415 | family 17, k = 0, chc cvar 0.1 vs equal less meridian | [-0.4942, -0.4078] beats; 120 cases | [-0.5104, -0.3917] beats; 60 cases |
| M3 | 1416 | family 17, k = 0, chc cvar 0.1 vs equal less pymc-marketing | [+0.0154, +0.0287] loses to; 120 cases | [+0.0155, +0.0286] loses to; 60 cases |
| M3 | 1418 | family 17, k = 0, chc cvar 0.1 vs equal less meridian tuned | [-0.6619, -0.6328] beats; 120 cases | [-0.6541, -0.6406] beats; 60 cases |
| M3 | 1419 | family 17, k = 4, margin less status quo | [+0.3945, +0.4895] loses to; 120 cases | [+0.4420, +0.4420] loses to; 60 cases |
| M3 | 1420 | family 17, k = 4, margin less equal split | [+0.1986, +0.3124] loses to; 120 cases | [+0.2555, +0.2555] loses to; 60 cases |
| M3 | 1421 | family 17, k = 4, margin less meridian | [+0.3686, +0.4707] loses to; 120 cases | [+0.4110, +0.4282] loses to; 60 cases |
| M3 | 1422 | family 17, k = 4, margin less pymc-marketing | [+0.3726, +0.4473] loses to; 120 cases | [+0.4047, +0.4152] loses to; 60 cases |
| M3 | 1424 | family 17, k = 4, margin less meridian tuned | [+0.3245, +0.4328] loses to; 120 cases | [+0.3682, +0.3891] loses to; 60 cases |
| M3 | 1425 | family 17, k = 4, margin guarded less status quo | [+0.3945, +0.4895] loses to; 120 cases | [+0.4420, +0.4420] loses to; 60 cases |
| M3 | 1426 | family 17, k = 4, margin guarded less equal split | [+0.1986, +0.3124] loses to; 120 cases | [+0.2555, +0.2555] loses to; 60 cases |
| M3 | 1427 | family 17, k = 4, margin guarded less meridian | [+0.3686, +0.4707] loses to; 120 cases | [+0.4110, +0.4282] loses to; 60 cases |
| M3 | 1428 | family 17, k = 4, margin guarded less pymc-marketing | [+0.3726, +0.4473] loses to; 120 cases | [+0.4047, +0.4152] loses to; 60 cases |
| M3 | 1430 | family 17, k = 4, margin guarded less meridian tuned | [+0.3245, +0.4328] loses to; 120 cases | [+0.3682, +0.3891] loses to; 60 cases |
| M3 | 1431 | family 17, k = 4, margin ranged less status quo | [+0.0221, +0.0456] loses to; 120 cases | [+0.0293, +0.0384] loses to; 60 cases |
| M3 | 1432 | family 17, k = 4, margin ranged less equal split | [-0.1735, -0.1318] beats; 120 cases | [-0.1572, -0.1481] beats; 60 cases |
| M3 | 1433 | family 17, k = 4, margin ranged less meridian | [-0.0047, +0.0277] ties; 120 cases | [+0.0024, +0.0206] loses to; 60 cases |
| M3 | 1434 | family 17, k = 4, margin ranged less pymc-marketing | [-0.0056, +0.0092] ties; 120 cases | [-0.0061, +0.0097] ties; 60 cases |
| M3 | 1436 | family 17, k = 4, margin ranged less meridian tuned | [-0.0484, -0.0107] beats; 120 cases | [-0.0399, -0.0191] beats; 60 cases |
| M3 | 1437 | family 17, k = 4, margin curved less status quo | [+0.0221, +0.0456] loses to; 120 cases | [+0.0293, +0.0384] loses to; 60 cases |
| M3 | 1438 | family 17, k = 4, margin curved less equal split | [-0.1735, -0.1318] beats; 120 cases | [-0.1572, -0.1481] beats; 60 cases |
| M3 | 1439 | family 17, k = 4, margin curved less meridian | [-0.0047, +0.0277] ties; 120 cases | [+0.0024, +0.0206] loses to; 60 cases |
| M3 | 1440 | family 17, k = 4, margin curved less pymc-marketing | [-0.0056, +0.0092] ties; 120 cases | [-0.0061, +0.0097] ties; 60 cases |
| M3 | 1442 | family 17, k = 4, margin curved less meridian tuned | [-0.0484, -0.0107] beats; 120 cases | [-0.0399, -0.0191] beats; 60 cases |
| M3 | 1443 | family 17, k = 4, margin curved noise less status quo | [+0.0523, +0.1215] loses to; 120 cases | [+0.0403, +0.1335] loses to; 60 cases |
| M3 | 1444 | family 17, k = 4, margin curved noise less equal split | [-0.1380, -0.0613] beats; 120 cases | [-0.1462, -0.0530] beats; 60 cases |
| M3 | 1445 | family 17, k = 4, margin curved noise less meridian | [+0.0298, +0.0993] loses to; 120 cases | [+0.0195, +0.1096] loses to; 60 cases |
| M3 | 1446 | family 17, k = 4, margin curved noise less pymc-marketing | [+0.0201, +0.0895] loses to; 120 cases | [+0.0064, +0.1033] loses to; 60 cases |
| M3 | 1448 | family 17, k = 4, margin curved noise less meridian tuned | [-0.0111, +0.0582] ties; 120 cases | [-0.0195, +0.0666] ties; 60 cases |
| M3 | 1449 | family 17, k = 4, margin held less status quo | [+0.0000, +0.0000] ties; 120 cases | [+0.0000, +0.0000] ties; 60 cases |
| M3 | 1450 | family 17, k = 4, margin held less equal split | [-0.1960, -0.1771] beats; 120 cases | [-0.1865, -0.1865] beats; 60 cases |
| M3 | 1451 | family 17, k = 4, margin held less meridian | [-0.0300, -0.0148] beats; 120 cases | [-0.0310, -0.0138] beats; 60 cases |
| M3 | 1452 | family 17, k = 4, margin held less pymc-marketing | [-0.0436, -0.0205] beats; 120 cases | [-0.0373, -0.0268] beats; 60 cases |
| M3 | 1454 | family 17, k = 4, margin held less meridian tuned | [-0.0730, -0.0537] beats; 120 cases | [-0.0738, -0.0529] beats; 60 cases |
| M3 | 1455 | family 17, k = 4, dlm plug-in less status quo | [-0.0055, +0.0026] ties; 120 cases | [-0.0041, +0.0012] ties; 60 cases |
| M3 | 1456 | family 17, k = 4, dlm plug-in less equal split | [-0.2001, -0.1758] beats; 120 cases | [-0.1906, -0.1853] beats; 60 cases |
| M3 | 1457 | family 17, k = 4, dlm plug-in less meridian | [-0.0329, -0.0147] beats; 120 cases | [-0.0328, -0.0148] beats; 60 cases |
| M3 | 1458 | family 17, k = 4, dlm plug-in less pymc-marketing | [-0.0429, -0.0240] beats; 120 cases | [-0.0389, -0.0281] beats; 60 cases |
| M3 | 1460 | family 17, k = 4, dlm plug-in less meridian tuned | [-0.0765, -0.0531] beats; 120 cases | [-0.0758, -0.0538] beats; 60 cases |
| M3 | 1461 | family 17, k = 4, dlm mixture less status quo | [-0.0047, +0.0046] ties; 120 cases | [-0.0027, +0.0027] ties; 60 cases |
| M3 | 1462 | family 17, k = 4, dlm mixture less equal split | [-0.1995, -0.1735] beats; 120 cases | [-0.1892, -0.1838] beats; 60 cases |
| M3 | 1463 | family 17, k = 4, dlm mixture less meridian | [-0.0320, -0.0128] beats; 120 cases | [-0.0317, -0.0131] beats; 60 cases |
| M3 | 1464 | family 17, k = 4, dlm mixture less pymc-marketing | [-0.0407, -0.0235] beats; 120 cases | [-0.0370, -0.0272] beats; 60 cases |
| M3 | 1466 | family 17, k = 4, dlm mixture less meridian tuned | [-0.0760, -0.0508] beats; 120 cases | [-0.0753, -0.0515] beats; 60 cases |
| M3 | 1467 | family 17, k = 4, dlm cvar 0.1 less status quo | [-0.0003, +0.0003] ties; 120 cases | [-0.0001, +0.0001] ties; 60 cases |
| M3 | 1468 | family 17, k = 4, dlm cvar 0.1 less equal split | [-0.1960, -0.1770] beats; 120 cases | [-0.1867, -0.1864] beats; 60 cases |
| M3 | 1469 | family 17, k = 4, dlm cvar 0.1 less meridian | [-0.0300, -0.0148] beats; 120 cases | [-0.0310, -0.0138] beats; 60 cases |
| M3 | 1470 | family 17, k = 4, dlm cvar 0.1 less pymc-marketing | [-0.0435, -0.0206] beats; 120 cases | [-0.0373, -0.0269] beats; 60 cases |
| M3 | 1472 | family 17, k = 4, dlm cvar 0.1 less meridian tuned | [-0.0731, -0.0537] beats; 120 cases | [-0.0738, -0.0529] beats; 60 cases |
| M3 | 1473 | family 17, k = 4, dlm cvar 0.1 vs equal less status quo | [+0.0229, +0.0414] loses to; 120 cases | [+0.0229, +0.0413] loses to; 60 cases |
| M3 | 1474 | family 17, k = 4, dlm cvar 0.1 vs equal less equal split | [-0.1638, -0.1450] beats; 120 cases | [-0.1636, -0.1452] beats; 60 cases |
| M3 | 1475 | family 17, k = 4, dlm cvar 0.1 vs equal less meridian | [+0.0009, +0.0186] loses to; 120 cases | [-0.0000, +0.0195] ties; 60 cases |
| M3 | 1476 | family 17, k = 4, dlm cvar 0.1 vs equal less pymc-marketing | [-0.0178, +0.0179] ties; 120 cases | [-0.0117, +0.0117] ties; 60 cases |
| M3 | 1478 | family 17, k = 4, dlm cvar 0.1 vs equal less meridian tuned | [-0.0396, -0.0229] beats; 120 cases | [-0.0411, -0.0214] beats; 60 cases |
| M3 | 1479 | family 17, k = 4, ridge less status quo | [+0.0505, +0.0980] loses to; 120 cases | [+0.0464, +0.1021] loses to; 60 cases |
| M3 | 1480 | family 17, k = 4, ridge less equal split | [-0.1392, -0.0853] beats; 120 cases | [-0.1401, -0.0844] beats; 60 cases |
| M3 | 1481 | family 17, k = 4, ridge less meridian | [+0.0271, +0.0767] loses to; 120 cases | [+0.0237, +0.0800] loses to; 60 cases |
| M3 | 1482 | family 17, k = 4, ridge less pymc-marketing | [+0.0168, +0.0675] loses to; 120 cases | [+0.0131, +0.0713] loses to; 60 cases |
| M3 | 1484 | family 17, k = 4, ridge less meridian tuned | [-0.0149, +0.0367] ties; 120 cases | [-0.0176, +0.0394] ties; 60 cases |
| M3 | 1485 | family 17, k = 4, chc less status quo | [+0.0025, +0.0152] loses to; 120 cases | [+0.0035, +0.0141] loses to; 60 cases |
| M3 | 1486 | family 17, k = 4, chc less equal split | [-0.1883, -0.1671] beats; 120 cases | [-0.1830, -0.1724] beats; 60 cases |
| M3 | 1487 | family 17, k = 4, chc less meridian | [-0.0221, -0.0050] beats; 120 cases | [-0.0232, -0.0040] beats; 60 cases |
| M3 | 1488 | family 17, k = 4, chc less pymc-marketing | [-0.0370, -0.0095] beats; 120 cases | [-0.0311, -0.0154] beats; 60 cases |
| M3 | 1490 | family 17, k = 4, chc less meridian tuned | [-0.0652, -0.0439] beats; 120 cases | [-0.0660, -0.0431] beats; 60 cases |
| M3 | 1491 | family 17, k = 4, chc cvar 0.1 vs equal less status quo | [+0.0166, +0.0315] loses to; 120 cases | [+0.0173, +0.0307] loses to; 60 cases |
| M3 | 1492 | family 17, k = 4, chc cvar 0.1 vs equal less equal split | [-0.1712, -0.1537] beats; 120 cases | [-0.1692, -0.1558] beats; 60 cases |
| M3 | 1493 | family 17, k = 4, chc cvar 0.1 vs equal less meridian | [-0.0060, +0.0093] ties; 120 cases | [-0.0073, +0.0106] ties; 60 cases |
| M3 | 1494 | family 17, k = 4, chc cvar 0.1 vs equal less pymc-marketing | [-0.0243, +0.0083] ties; 120 cases | [-0.0178, +0.0017] ties; 60 cases |
| M3 | 1496 | family 17, k = 4, chc cvar 0.1 vs equal less meridian tuned | [-0.0475, -0.0311] beats; 120 cases | [-0.0487, -0.0299] beats; 60 cases |
| M3 | 1497 | family 17, k = 4, anchored less status quo | [+0.6020, +0.6567] loses to; 120 cases | [+0.6062, +0.6525] loses to; 60 cases |
| M3 | 1498 | family 17, k = 4, anchored less equal split | [+0.4090, +0.4767] loses to; 120 cases | [+0.4197, +0.4660] loses to; 60 cases |
| M3 | 1499 | family 17, k = 4, anchored less meridian | [+0.5781, +0.6358] loses to; 120 cases | [+0.5844, +0.6295] loses to; 60 cases |
| M3 | 1500 | family 17, k = 4, anchored less pymc-marketing | [+0.5740, +0.6206] loses to; 120 cases | [+0.5720, +0.6226] loses to; 60 cases |
| M3 | 1502 | family 17, k = 4, anchored less meridian tuned | [+0.5356, +0.5964] loses to; 120 cases | [+0.5448, +0.5871] loses to; 60 cases |
| M3 | 1503 | family 17, k = 4, anchored curved less status quo | [+0.1193, +0.2050] loses to; 120 cases | [+0.1038, +0.2205] loses to; 60 cases |
| M3 | 1504 | family 17, k = 4, anchored curved less equal split | [-0.0702, +0.0215] ties; 120 cases | [-0.0827, +0.0340] ties; 60 cases |
| M3 | 1505 | family 17, k = 4, anchored curved less meridian | [+0.0955, +0.1841] loses to; 120 cases | [+0.0805, +0.1991] loses to; 60 cases |
| M3 | 1506 | family 17, k = 4, anchored curved less pymc-marketing | [+0.0879, +0.1723] loses to; 120 cases | [+0.0711, +0.1890] loses to; 60 cases |
| M3 | 1508 | family 17, k = 4, anchored curved less meridian tuned | [+0.0541, +0.1435] loses to; 120 cases | [+0.0402, +0.1574] loses to; 60 cases |
| M3 | 1509 | family 17, k = 4, anchored held less status quo | [+0.0000, +0.0000] ties; 120 cases | [+0.0000, +0.0000] ties; 60 cases |
| M3 | 1510 | family 17, k = 4, anchored held less equal split | [-0.1960, -0.1771] beats; 120 cases | [-0.1865, -0.1865] beats; 60 cases |
| M3 | 1511 | family 17, k = 4, anchored held less meridian | [-0.0300, -0.0148] beats; 120 cases | [-0.0310, -0.0138] beats; 60 cases |
| M3 | 1512 | family 17, k = 4, anchored held less pymc-marketing | [-0.0436, -0.0205] beats; 120 cases | [-0.0373, -0.0268] beats; 60 cases |
| M3 | 1514 | family 17, k = 4, anchored held less meridian tuned | [-0.0730, -0.0537] beats; 120 cases | [-0.0738, -0.0529] beats; 60 cases |
| M3 | 1521 | family 17, k = 4, stacked less status quo | [+0.0004, +0.0135] loses to; 120 cases | [+0.0030, +0.0110] loses to; 60 cases |
| M3 | 1522 | family 17, k = 4, stacked less equal split | [-0.1944, -0.1647] beats; 120 cases | [-0.1835, -0.1755] beats; 60 cases |
| M3 | 1523 | family 17, k = 4, stacked less meridian | [-0.0268, -0.0041] beats; 120 cases | [-0.0255, -0.0053] beats; 60 cases |
| M3 | 1524 | family 17, k = 4, stacked less pymc-marketing | [-0.0332, -0.0170] beats; 120 cases | [-0.0309, -0.0193] beats; 60 cases |
| M3 | 1526 | family 17, k = 4, stacked less meridian tuned | [-0.0706, -0.0422] beats; 120 cases | [-0.0687, -0.0441] beats; 60 cases |
| M3 | 1527 | family 17, k = 4, cvar 0.1 less status quo | [-0.0015, +0.0003] ties; 120 cases | [-0.0011, -0.0001] beats; 60 cases |
| M3 | 1528 | family 17, k = 4, cvar 0.1 less equal split | [-0.1968, -0.1774] beats; 120 cases | [-0.1877, -0.1866] beats; 60 cases |
| M3 | 1529 | family 17, k = 4, cvar 0.1 less meridian | [-0.0306, -0.0154] beats; 120 cases | [-0.0315, -0.0144] beats; 60 cases |
| M3 | 1530 | family 17, k = 4, cvar 0.1 less pymc-marketing | [-0.0440, -0.0214] beats; 120 cases | [-0.0380, -0.0274] beats; 60 cases |
| M3 | 1532 | family 17, k = 4, cvar 0.1 less meridian tuned | [-0.0737, -0.0542] beats; 120 cases | [-0.0744, -0.0536] beats; 60 cases |
| M3 | 1533 | family 17, k = 4, cvar 0.1 vs equal less status quo | [+0.0100, +0.0216] loses to; 120 cases | [+0.0091, +0.0226] loses to; 60 cases |
| M3 | 1534 | family 17, k = 4, cvar 0.1 vs equal less equal split | [-0.1796, -0.1618] beats; 120 cases | [-0.1774, -0.1639] beats; 60 cases |
| M3 | 1535 | family 17, k = 4, cvar 0.1 vs equal less meridian | [-0.0138, +0.0007] ties; 120 cases | [-0.0156, +0.0025] ties; 60 cases |
| M3 | 1536 | family 17, k = 4, cvar 0.1 vs equal less pymc-marketing | [-0.0311, -0.0014] beats; 120 cases | [-0.0260, -0.0064] beats; 60 cases |
| M3 | 1538 | family 17, k = 4, cvar 0.1 vs equal less meridian tuned | [-0.0548, -0.0403] beats; 120 cases | [-0.0559, -0.0392] beats; 60 cases |
| M3 | 1539 | family 17, k = 4, gs held less stacked | [-0.0135, -0.0004] beats; 120 cases | [-0.0110, -0.0030] beats; 60 cases |
| M4 | 1 | family 0, k = 0, margin held less status quo | [-0.1547, -0.1183] beats; fallback [-0.1547, -0.1183]; 310 cases | [-0.1542, -0.1180] beats; fallback [-0.1542, -0.1180]; 310 cases |
| M4 | 2 | family 0, k = 0, margin held less equal split | [-0.3598, -0.2924] beats; fallback [-0.3598, -0.2924]; 310 cases | [-0.3596, -0.2926] beats; fallback [-0.3596, -0.2926]; 310 cases |
| M4 | 3 | family 0, k = 0, margin held less meridian | [-0.0647, -0.0309] beats; fallback [-0.0647, -0.0309]; 310 cases | [-0.0647, -0.0310] beats; fallback [-0.0647, -0.0310]; 310 cases |
| M4 | 4 | family 0, k = 0, margin held less pymc-marketing | [-0.1544, -0.0971] beats; fallback [-0.1544, -0.0971]; 310 cases | [-0.1548, -0.0978] beats; fallback [-0.1548, -0.0978]; 310 cases |
| M4 | 5 | family 0, k = 0, margin held less orbit | [-0.2400, -0.1724] beats; fallback [-0.2400, -0.1724]; 310 cases | [-0.2397, -0.1724] beats; fallback [-0.2397, -0.1724]; 310 cases |
| M4 | 6 | family 0, k = 4, anchored floored less status quo | [-0.2585, -0.2272] beats; fallback [-0.2585, -0.2272]; 310 cases | [-0.2578, -0.2266] beats; fallback [-0.2578, -0.2266]; 310 cases |
| M4 | 7 | family 0, k = 4, anchored floored less equal split | [-0.4678, -0.3971] beats; fallback [-0.4678, -0.3971]; 310 cases | [-0.4671, -0.3968] beats; fallback [-0.4671, -0.3968]; 310 cases |
| M4 | 8 | family 0, k = 4, anchored floored less meridian | [-0.0765, -0.0589] beats; fallback [-0.0765, -0.0589]; 310 cases | [-0.0763, -0.0588] beats; fallback [-0.0763, -0.0588]; 310 cases |
| M4 | 9 | family 0, k = 4, anchored floored less pymc-marketing | [+0.0048, +0.0144] loses to; fallback [+0.0048, +0.0144]; 310 cases | [+0.0053, +0.0149] loses to; fallback [+0.0053, +0.0149]; 310 cases |
| M4 | 10 | family 0, k = 4, anchored floored less orbit | [-0.0610, -0.0349] beats; fallback [-0.0610, -0.0349]; 310 cases | [-0.0615, -0.0355] beats; fallback [-0.0615, -0.0355]; 310 cases |
| M4 | 11 | family 1, k = 0, margin held less status quo | [-0.1960, -0.1438] beats; fallback [-0.1960, -0.1438]; 522 cases | [-0.1970, -0.1449] beats; fallback [-0.1970, -0.1449]; 522 cases |
| M4 | 12 | family 1, k = 0, margin held less equal split | [-0.1628, -0.1092] beats; fallback [-0.1628, -0.1092]; 522 cases | [-0.1646, -0.1109] beats; fallback [-0.1646, -0.1109]; 522 cases |
| M4 | 13 | family 1, k = 0, margin held less meridian | [-0.1192, -0.0741] beats; fallback [-0.1192, -0.0741]; 522 cases | [-0.1201, -0.0751] beats; fallback [-0.1201, -0.0751]; 522 cases |
| M4 | 14 | family 1, k = 0, margin held less pymc-marketing | [-0.2084, -0.1317] beats; fallback [-0.2084, -0.1317]; 522 cases | [-0.2096, -0.1329] beats; fallback [-0.2096, -0.1329]; 522 cases |
| M4 | 15 | family 1, k = 0, margin held less orbit | [-0.2498, -0.1642] beats; fallback [-0.2498, -0.1642]; 522 cases | [-0.2514, -0.1659] beats; fallback [-0.2514, -0.1659]; 522 cases |
| M4 | 16 | family 1, k = 4, anchored floored less status quo | [-0.3234, -0.2646] beats; fallback [-0.3234, -0.2646]; 522 cases | [-0.3246, -0.2658] beats; fallback [-0.3246, -0.2658]; 522 cases |
| M4 | 17 | family 1, k = 4, anchored floored less equal split | [-0.2930, -0.2273] beats; fallback [-0.2930, -0.2273]; 522 cases | [-0.2950, -0.2292] beats; fallback [-0.2950, -0.2292]; 522 cases |
| M4 | 18 | family 1, k = 4, anchored floored less meridian | [-0.1366, -0.1024] beats; fallback [-0.1366, -0.1024]; 522 cases | [-0.1367, -0.1025] beats; fallback [-0.1367, -0.1025]; 522 cases |
| M4 | 19 | family 1, k = 4, anchored floored less pymc-marketing | [-0.0013, +0.0194] loses to; fallback [-0.0013, +0.0194]; 522 cases | [+0.0002, +0.0218] loses to; fallback [+0.0002, +0.0218]; 522 cases |
| M4 | 20 | family 1, k = 4, anchored floored less orbit | [-0.0681, -0.0297] beats; fallback [-0.0681, -0.0297]; 522 cases | [-0.0675, -0.0292] beats; fallback [-0.0675, -0.0292]; 522 cases |
| M4 | 21 | family 2, k = 0, margin held less status quo | [-0.1062, -0.0636] beats; fallback [-0.1062, -0.0636]; 270 cases | [-0.1062, -0.0639] beats; fallback [-0.1062, -0.0639]; 270 cases |
| M4 | 22 | family 2, k = 0, margin held less equal split | [-0.0841, -0.0379] beats; fallback [-0.0841, -0.0379]; 270 cases | [-0.0845, -0.0386] beats; fallback [-0.0845, -0.0386]; 270 cases |
| M4 | 23 | family 2, k = 0, margin held less meridian | [-0.0719, -0.0287] beats; fallback [-0.0719, -0.0287]; 270 cases | [-0.0723, -0.0293] beats; fallback [-0.0723, -0.0293]; 270 cases |
| M4 | 24 | family 2, k = 0, margin held less pymc-marketing | [-0.1788, -0.1108] beats; fallback [-0.1788, -0.1108]; 270 cases | [-0.1801, -0.1123] beats; fallback [-0.1801, -0.1123]; 270 cases |
| M4 | 25 | family 2, k = 0, margin held less orbit | [-0.1562, -0.0986] beats; fallback [-0.1562, -0.0986]; 270 cases | [-0.1566, -0.0994] beats; fallback [-0.1566, -0.0994]; 270 cases |
| M4 | 26 | family 2, k = 4, anchored floored less status quo | [-0.1923, -0.1529] beats; fallback [-0.1923, -0.1529]; 270 cases | [-0.1927, -0.1536] beats; fallback [-0.1927, -0.1536]; 270 cases |
| M4 | 27 | family 2, k = 4, anchored floored less equal split | [-0.1698, -0.1277] beats; fallback [-0.1698, -0.1277]; 270 cases | [-0.1707, -0.1288] beats; fallback [-0.1707, -0.1288]; 270 cases |
| M4 | 28 | family 2, k = 4, anchored floored less meridian | [-0.0992, -0.0738] beats; fallback [-0.0992, -0.0738]; 270 cases | [-0.0993, -0.0740] beats; fallback [-0.0993, -0.0740]; 270 cases |
| M4 | 29 | family 2, k = 4, anchored floored less pymc-marketing | [-0.0034, +0.0068] ties; fallback [-0.0034, +0.0068]; 270 cases | [-0.0031, +0.0070] ties; fallback [-0.0031, +0.0070]; 270 cases |
| M4 | 30 | family 2, k = 4, anchored floored less orbit | [-0.0866, -0.0554] beats; fallback [-0.0866, -0.0554]; 270 cases | [-0.0877, -0.0565] beats; fallback [-0.0877, -0.0565]; 270 cases |
| M4 | 31 | family 3, k = 0, margin held less status quo | [-0.0822, -0.0451] beats; fallback [-0.0822, -0.0451]; 270 cases | [-0.0823, -0.0454] beats; fallback [-0.0823, -0.0454]; 270 cases |
| M4 | 32 | family 3, k = 0, margin held less equal split | [-0.0723, -0.0351] beats; fallback [-0.0723, -0.0351]; 270 cases | [-0.0730, -0.0359] beats; fallback [-0.0730, -0.0359]; 270 cases |
| M4 | 33 | family 3, k = 0, margin held less meridian | [-0.0485, -0.0174] beats; fallback [-0.0485, -0.0174]; 270 cases | [-0.0484, -0.0175] beats; fallback [-0.0484, -0.0175]; 270 cases |
| M4 | 34 | family 3, k = 0, margin held less pymc-marketing | [-0.1262, -0.0694] beats; fallback [-0.1262, -0.0694]; 270 cases | [-0.1263, -0.0698] beats; fallback [-0.1263, -0.0698]; 270 cases |
| M4 | 35 | family 3, k = 0, margin held less orbit | [-0.1461, -0.0823] beats; fallback [-0.1461, -0.0823]; 270 cases | [-0.1461, -0.0827] beats; fallback [-0.1461, -0.0827]; 270 cases |
| M4 | 36 | family 3, k = 4, anchored floored less status quo | [-0.1911, -0.1530] beats; fallback [-0.1911, -0.1530]; 270 cases | [-0.1912, -0.1534] beats; fallback [-0.1912, -0.1534]; 270 cases |
| M4 | 37 | family 3, k = 4, anchored floored less equal split | [-0.1834, -0.1408] beats; fallback [-0.1834, -0.1408]; 270 cases | [-0.1841, -0.1417] beats; fallback [-0.1841, -0.1417]; 270 cases |
| M4 | 38 | family 3, k = 4, anchored floored less meridian | [-0.0910, -0.0674] beats; fallback [-0.0910, -0.0674]; 270 cases | [-0.0909, -0.0674] beats; fallback [-0.0909, -0.0674]; 270 cases |
| M4 | 39 | family 3, k = 4, anchored floored less pymc-marketing | [+0.0047, +0.0155] loses to; fallback [+0.0047, +0.0155]; 270 cases | [+0.0054, +0.0165] loses to; fallback [+0.0054, +0.0165]; 270 cases |
| M4 | 40 | family 3, k = 4, anchored floored less orbit | [-0.0756, -0.0460] beats; fallback [-0.0756, -0.0460]; 270 cases | [-0.0760, -0.0465] beats; fallback [-0.0760, -0.0465]; 270 cases |
| M4 | 41 | family 4, k = 0, margin held less status quo | [-0.2729, -0.2177] beats; fallback [-0.2729, -0.2177]; 522 cases | [-0.2740, -0.2188] beats; fallback [-0.2740, -0.2188]; 522 cases |
| M4 | 42 | family 4, k = 0, margin held less equal split | [-0.4100, -0.3403] beats; fallback [-0.4100, -0.3403]; 522 cases | [-0.4115, -0.3418] beats; fallback [-0.4115, -0.3418]; 522 cases |
| M4 | 43 | family 4, k = 0, margin held less meridian | [-0.1199, -0.0658] beats; fallback [-0.1199, -0.0658]; 522 cases | [-0.1200, -0.0661] beats; fallback [-0.1200, -0.0661]; 522 cases |
| M4 | 44 | family 4, k = 0, margin held less pymc-marketing | [+0.0997, +0.1708] loses to; fallback [+0.0997, +0.1708]; 522 cases | [+0.0998, +0.1707] loses to; fallback [+0.0998, +0.1707]; 522 cases |
| M4 | 45 | family 4, k = 0, margin held less orbit | [+0.0997, +0.1727] loses to; fallback [+0.0997, +0.1727]; 522 cases | [+0.0997, +0.1725] loses to; fallback [+0.0997, +0.1725]; 522 cases |
| M4 | 46 | family 4, k = 4, anchored floored less status quo | [-0.4075, -0.3386] beats; fallback [-0.4075, -0.3386]; 522 cases | [-0.4088, -0.3400] beats; fallback [-0.4088, -0.3400]; 522 cases |
| M4 | 47 | family 4, k = 4, anchored floored less equal split | [-0.5484, -0.4573] beats; fallback [-0.5484, -0.4573]; 522 cases | [-0.5503, -0.4593] beats; fallback [-0.5503, -0.4593]; 522 cases |
| M4 | 48 | family 4, k = 4, anchored floored less meridian | [-0.0863, -0.0467] beats; fallback [-0.0863, -0.0467]; 522 cases | [-0.0861, -0.0466] beats; fallback [-0.0861, -0.0466]; 522 cases |
| M4 | 49 | family 4, k = 4, anchored floored less pymc-marketing | [-0.0178, +0.0044] ties; fallback [-0.0178, +0.0044]; 522 cases | [-0.0187, +0.0037] ties; fallback [-0.0187, +0.0037]; 522 cases |
| M4 | 50 | family 4, k = 4, anchored floored less orbit | [-0.0410, +0.0133] ties; fallback [-0.0410, +0.0133]; 522 cases | [-0.0414, +0.0127] ties; fallback [-0.0414, +0.0127]; 522 cases |
| M4 | 51 | family 5, k = 0, margin held less status quo | [-0.1109, -0.0647] beats; fallback [-0.1109, -0.0647]; 240 cases | [-0.1105, -0.0646] beats; fallback [-0.1105, -0.0646]; 240 cases |
| M4 | 52 | family 5, k = 0, margin held less equal split | [-0.0916, -0.0462] beats; fallback [-0.0916, -0.0462]; 240 cases | [-0.0926, -0.0473] beats; fallback [-0.0926, -0.0473]; 240 cases |
| M4 | 53 | family 5, k = 0, margin held less meridian | [-0.0677, -0.0275] beats; fallback [-0.0677, -0.0275]; 240 cases | [-0.0673, -0.0274] beats; fallback [-0.0673, -0.0274]; 240 cases |
| M4 | 54 | family 5, k = 0, margin held less pymc-marketing | [-0.1607, -0.0892] beats; fallback [-0.1607, -0.0892]; 240 cases | [-0.1609, -0.0899] beats; fallback [-0.1609, -0.0899]; 240 cases |
| M4 | 55 | family 5, k = 0, margin held less orbit | [-0.1811, -0.1046] beats; fallback [-0.1811, -0.1046]; 240 cases | [-0.1806, -0.1046] beats; fallback [-0.1806, -0.1046]; 240 cases |
| M4 | 56 | family 5, k = 4, anchored floored less status quo | [-0.2084, -0.1683] beats; fallback [-0.2084, -0.1683]; 240 cases | [-0.2085, -0.1687] beats; fallback [-0.2085, -0.1687]; 240 cases |
| M4 | 57 | family 5, k = 4, anchored floored less equal split | [-0.1941, -0.1447] beats; fallback [-0.1941, -0.1447]; 240 cases | [-0.1953, -0.1460] beats; fallback [-0.1953, -0.1460]; 240 cases |
| M4 | 58 | family 5, k = 4, anchored floored less meridian | [-0.1081, -0.0821] beats; fallback [-0.1081, -0.0821]; 240 cases | [-0.1080, -0.0822] beats; fallback [-0.1080, -0.0822]; 240 cases |
| M4 | 59 | family 5, k = 4, anchored floored less pymc-marketing | [-0.0023, +0.0056] ties; fallback [-0.0023, +0.0056]; 240 cases | [-0.0024, +0.0055] ties; fallback [-0.0024, +0.0055]; 240 cases |
| M4 | 60 | family 5, k = 4, anchored floored less orbit | [-0.0951, -0.0627] beats; fallback [-0.0951, -0.0627]; 240 cases | [-0.0957, -0.0635] beats; fallback [-0.0957, -0.0635]; 240 cases |
| M4 | 61 | family 6, k = 0, margin held less status quo | [-0.1325, -0.0844] beats; fallback [-0.1325, -0.0844]; 240 cases | [-0.1330, -0.0852] beats; fallback [-0.1330, -0.0852]; 240 cases |
| M4 | 62 | family 6, k = 0, margin held less equal split | [-0.1065, -0.0673] beats; fallback [-0.1065, -0.0673]; 240 cases | [-0.1072, -0.0682] beats; fallback [-0.1072, -0.0682]; 240 cases |
| M4 | 63 | family 6, k = 0, margin held less meridian | [-0.0891, -0.0440] beats; fallback [-0.0891, -0.0440]; 240 cases | [-0.0898, -0.0450] beats; fallback [-0.0898, -0.0450]; 240 cases |
| M4 | 64 | family 6, k = 0, margin held less pymc-marketing | [-0.3448, -0.2428] beats; fallback [-0.3448, -0.2428]; 240 cases | [-0.3464, -0.2449] beats; fallback [-0.3464, -0.2449]; 240 cases |
| M4 | 65 | family 6, k = 0, margin held less orbit | [-0.4618, -0.3456] beats; fallback [-0.4618, -0.3456]; 240 cases | [-0.4635, -0.3480] beats; fallback [-0.4635, -0.3480]; 240 cases |
| M4 | 66 | family 6, k = 4, anchored floored less status quo | [-0.1464, -0.0941] beats; fallback [-0.1464, -0.0941]; 240 cases | [-0.1473, -0.0954] beats; fallback [-0.1473, -0.0954]; 240 cases |
| M4 | 67 | family 6, k = 4, anchored floored less equal split | [-0.1236, -0.0739] beats; fallback [-0.1236, -0.0739]; 240 cases | [-0.1239, -0.0746] beats; fallback [-0.1239, -0.0746]; 240 cases |
| M4 | 68 | family 6, k = 4, anchored floored less meridian | [-0.0522, -0.0141] beats; fallback [-0.0522, -0.0141]; 240 cases | [-0.0525, -0.0146] beats; fallback [-0.0525, -0.0146]; 240 cases |
| M4 | 69 | family 6, k = 4, anchored floored less pymc-marketing | [+0.0163, +0.0427] loses to; fallback [+0.0163, +0.0427]; 240 cases | [+0.0164, +0.0427] loses to; fallback [+0.0164, +0.0427]; 240 cases |
| M4 | 70 | family 6, k = 4, anchored floored less orbit | [-0.0805, -0.0328] beats; fallback [-0.0805, -0.0328]; 240 cases | [-0.0821, -0.0344] beats; fallback [-0.0821, -0.0344]; 240 cases |
| M4 | 71 | family 12, k = 0, margin held less status quo | [-0.0676, -0.0226] beats; fallback [-0.0676, -0.0226]; 460 cases | [-0.0706, -0.0249] beats; fallback [-0.0706, -0.0249]; 460 cases |
| M4 | 72 | family 12, k = 0, margin held less equal split | [-0.1931, -0.1101] beats; fallback [-0.1931, -0.1101]; 460 cases | [-0.2036, -0.1162] beats; fallback [-0.2036, -0.1162]; 460 cases |
| M4 | 73 | family 12, k = 0, margin held less meridian | [-0.0371, +0.0042] ties; fallback [-0.0371, +0.0042]; 460 cases | [-0.0427, +0.0011] ties; fallback [-0.0427, +0.0011]; 460 cases |
| M4 | 74 | family 12, k = 0, margin held less pymc-marketing | [-0.1141, -0.0528] beats; fallback [-0.1141, -0.0528]; 460 cases | [-0.1158, -0.0545] beats; fallback [-0.1158, -0.0545]; 460 cases |
| M4 | 75 | family 12, k = 0, margin held less orbit | [-0.2222, -0.1169] beats; fallback [-0.2222, -0.1169]; 460 cases | [-0.2351, -0.1245] beats; fallback [-0.2351, -0.1245]; 460 cases |
| M4 | 76 | family 12, k = 4, anchored floored less status quo | [-0.1717, -0.1154] beats; fallback [-0.1717, -0.1154]; 460 cases | [-0.1767, -0.1188] beats; fallback [-0.1767, -0.1188]; 460 cases |
| M4 | 77 | family 12, k = 4, anchored floored less equal split | [-0.2959, -0.2041] beats; fallback [-0.2959, -0.2041]; 460 cases | [-0.3071, -0.2107] beats; fallback [-0.3071, -0.2107]; 460 cases |
| M4 | 78 | family 12, k = 4, anchored floored less meridian | [-0.0198, -0.0067] beats; fallback [-0.0198, -0.0067]; 460 cases | [-0.0199, -0.0068] beats; fallback [-0.0199, -0.0068]; 460 cases |
| M4 | 79 | family 12, k = 4, anchored floored less pymc-marketing | [-0.0100, +0.0005] ties; fallback [-0.0100, +0.0005]; 460 cases | [-0.0099, +0.0006] ties; fallback [-0.0099, +0.0006]; 460 cases |
| M4 | 80 | family 12, k = 4, anchored floored less orbit | [-0.0241, -0.0079] beats; fallback [-0.0241, -0.0079]; 460 cases | [-0.0246, -0.0083] beats; fallback [-0.0246, -0.0083]; 460 cases |
| M4 | 81 | family 13, k = 0, margin held less status quo | [-0.0935, -0.0612] beats; fallback [-0.0935, -0.0612]; 520 cases | [-0.0932, -0.0610] beats; fallback [-0.0932, -0.0610]; 520 cases |
| M4 | 82 | family 13, k = 0, margin held less equal split | [-0.0467, -0.0170] beats; fallback [-0.0467, -0.0170]; 520 cases | [-0.0468, -0.0172] beats; fallback [-0.0468, -0.0172]; 520 cases |
| M4 | 83 | family 13, k = 0, margin held less meridian | [-0.0371, -0.0110] beats; fallback [-0.0371, -0.0110]; 520 cases | [-0.0373, -0.0112] beats; fallback [-0.0373, -0.0112]; 520 cases |
| M4 | 84 | family 13, k = 0, margin held less pymc-marketing | [-0.2814, -0.2275] beats; fallback [-0.2814, -0.2275]; 520 cases | [-0.2818, -0.2280] beats; fallback [-0.2818, -0.2280]; 520 cases |
| M4 | 85 | family 13, k = 0, margin held less orbit | [-0.4053, -0.3434] beats; fallback [-0.4053, -0.3434]; 520 cases | [-0.4054, -0.3437] beats; fallback [-0.4054, -0.3437]; 520 cases |
| M4 | 86 | family 13, k = 4, anchored floored less status quo | [-0.1008, -0.0624] beats; fallback [-0.1008, -0.0624]; 520 cases | [-0.1003, -0.0620] beats; fallback [-0.1003, -0.0620]; 520 cases |
| M4 | 87 | family 13, k = 4, anchored floored less equal split | [-0.0562, -0.0159] beats; fallback [-0.0562, -0.0159]; 520 cases | [-0.0561, -0.0159] beats; fallback [-0.0561, -0.0159]; 520 cases |
| M4 | 88 | family 13, k = 4, anchored floored less meridian | [-0.0418, -0.0134] beats; fallback [-0.0418, -0.0134]; 520 cases | [-0.0413, -0.0130] beats; fallback [-0.0413, -0.0130]; 520 cases |
| M4 | 89 | family 13, k = 4, anchored floored less pymc-marketing | [-0.0041, +0.0132] ties; fallback [-0.0041, +0.0132]; 520 cases | [-0.0039, +0.0133] ties; fallback [-0.0039, +0.0133]; 520 cases |
| M4 | 90 | family 13, k = 4, anchored floored less orbit | [-0.1464, -0.1077] beats; fallback [-0.1464, -0.1077]; 520 cases | [-0.1468, -0.1082] beats; fallback [-0.1468, -0.1082]; 520 cases |
| M4 | 91 | family 14, k = 0, margin held less status quo | [-0.5191, -0.4013] beats; fallback [-0.5191, -0.4013]; 520 cases | [-0.5231, -0.4050] beats; fallback [-0.5231, -0.4050]; 520 cases |
| M4 | 92 | family 14, k = 0, margin held less equal split | [-0.8065, -0.6728] beats; fallback [-0.8065, -0.6728]; 520 cases | [-0.8098, -0.6761] beats; fallback [-0.8098, -0.6761]; 520 cases |
| M4 | 93 | family 14, k = 0, margin held less meridian | [-0.1704, -0.0869] beats; fallback [-0.1704, -0.0869]; 520 cases | [-0.1731, -0.0894] beats; fallback [-0.1731, -0.0894]; 520 cases |
| M4 | 94 | family 14, k = 0, margin held less pymc-marketing | [-0.1598, -0.0721] beats; fallback [-0.1598, -0.0721]; 520 cases | [-0.1617, -0.0740] beats; fallback [-0.1617, -0.0740]; 520 cases |
| M4 | 95 | family 14, k = 0, margin held less orbit | [-0.3754, -0.2613] beats; fallback [-0.3754, -0.2613]; 520 cases | [-0.3775, -0.2635] beats; fallback [-0.3775, -0.2635]; 520 cases |
| M4 | 96 | family 14, k = 4, anchored floored less status quo | [-0.3785, -0.2591] beats; fallback [-0.3785, -0.2591]; 520 cases | [-0.3814, -0.2620] beats; fallback [-0.3814, -0.2620]; 520 cases |
| M4 | 97 | family 14, k = 4, anchored floored less equal split | [-0.6677, -0.5288] beats; fallback [-0.6677, -0.5288]; 520 cases | [-0.6707, -0.5319] beats; fallback [-0.6707, -0.5319]; 520 cases |
| M4 | 98 | family 14, k = 4, anchored floored less meridian | [-0.1171, -0.0458] beats; fallback [-0.1171, -0.0458]; 520 cases | [-0.1193, -0.0479] beats; fallback [-0.1193, -0.0479]; 520 cases |
| M4 | 99 | family 14, k = 4, anchored floored less pymc-marketing | [-0.0506, +0.0018] ties; fallback [-0.0506, +0.0018]; 520 cases | [-0.0495, +0.0029] ties; fallback [-0.0495, +0.0029]; 520 cases |
| M4 | 100 | family 14, k = 4, anchored floored less orbit | [-0.1934, -0.1086] beats; fallback [-0.1934, -0.1086]; 520 cases | [-0.1947, -0.1101] beats; fallback [-0.1947, -0.1101]; 520 cases |
| M4 | 101 | family 17, k = 0, margin held less status quo | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 240 cases | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 120 cases |
| M4 | 102 | family 17, k = 0, margin held less equal split | [-0.1931, -0.1799] beats; fallback [-0.1931, -0.1799]; 240 cases | [-0.1865, -0.1865] beats; fallback [-0.1865, -0.1865]; 120 cases |
| M4 | 103 | family 17, k = 0, margin held less meridian | [-0.4899, -0.4309] beats; fallback [-0.4899, -0.4309]; 240 cases | [-0.4983, -0.4188] beats; fallback [-0.4983, -0.4188]; 120 cases |
| M4 | 104 | family 17, k = 0, margin held less pymc-marketing | [-0.0040, +0.0005] ties; fallback [-0.0040, +0.0005]; 240 cases | [-0.0033, -0.0005] beats; fallback [-0.0033, -0.0005]; 120 cases |
| M4 | 105 | family 17, k = 0, margin held less orbit | [-0.1899, -0.1365] beats; fallback [-0.1899, -0.1365]; 240 cases | [-0.1949, -0.1354] beats; fallback [-0.1949, -0.1354]; 120 cases |
| M4 | 106 | family 17, k = 4, anchored floored less status quo | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 240 cases | [+0.0000, +0.0000] ties; fallback [+0.0000, +0.0000]; 120 cases |
| M4 | 107 | family 17, k = 4, anchored floored less equal split | [-0.1931, -0.1799] beats; fallback [-0.1931, -0.1799]; 240 cases | [-0.1865, -0.1865] beats; fallback [-0.1865, -0.1865]; 120 cases |
| M4 | 108 | family 17, k = 4, anchored floored less meridian | [-0.0281, -0.0178] beats; fallback [-0.0281, -0.0178]; 240 cases | [-0.0290, -0.0181] beats; fallback [-0.0290, -0.0181]; 120 cases |
| M4 | 109 | family 17, k = 4, anchored floored less pymc-marketing | [-0.0373, -0.0215] beats; fallback [-0.0373, -0.0215]; 240 cases | [-0.0344, -0.0263] beats; fallback [-0.0344, -0.0263]; 120 cases |
| M4 | 110 | family 17, k = 4, anchored floored less orbit | [-0.0761, -0.0517] beats; fallback [-0.0761, -0.0517]; 240 cases | [-0.0813, -0.0518] beats; fallback [-0.0813, -0.0518]; 120 cases |
| M4 | 111 | family 18, k = 0, margin held less status quo | [-0.1277, -0.0828] beats; fallback [-0.1277, -0.0828]; 240 cases | [-0.1277, -0.0831] beats; fallback [-0.1277, -0.0831]; 240 cases |
| M4 | 112 | family 18, k = 0, margin held less equal split | [-0.1037, -0.0589] beats; fallback [-0.1037, -0.0589]; 240 cases | [-0.1043, -0.0597] beats; fallback [-0.1043, -0.0597]; 240 cases |
| M4 | 113 | family 18, k = 0, margin held less meridian | [-0.0817, -0.0410] beats; fallback [-0.0817, -0.0410]; 240 cases | [-0.0820, -0.0416] beats; fallback [-0.0820, -0.0416]; 240 cases |
| M4 | 114 | family 18, k = 0, margin held less pymc-marketing | [-0.1834, -0.1068] beats; fallback [-0.1834, -0.1068]; 240 cases | [-0.1838, -0.1077] beats; fallback [-0.1838, -0.1077]; 240 cases |
| M4 | 115 | family 18, k = 0, margin held less orbit | [-0.1229, -0.0629] beats; fallback [-0.1230, -0.0633]; 239 cases | [-0.1233, -0.0637] beats; fallback [-0.1234, -0.0640]; 239 cases |
| M4 | 116 | family 18, k = 4, anchored floored less status quo | [-0.2214, -0.1780] beats; fallback [-0.2214, -0.1780]; 240 cases | [-0.2216, -0.1786] beats; fallback [-0.2216, -0.1786]; 240 cases |
| M4 | 117 | family 18, k = 4, anchored floored less equal split | [-0.2001, -0.1514] beats; fallback [-0.2001, -0.1514]; 240 cases | [-0.2010, -0.1525] beats; fallback [-0.2010, -0.1525]; 240 cases |
| M4 | 118 | family 18, k = 4, anchored floored less meridian | [-0.1085, -0.0819] beats; fallback [-0.1085, -0.0819]; 240 cases | [-0.1084, -0.0821] beats; fallback [-0.1084, -0.0821]; 240 cases |
| M4 | 119 | family 18, k = 4, anchored floored less pymc-marketing | [-0.0023, +0.0094] ties; fallback [-0.0023, +0.0094]; 240 cases | [-0.0021, +0.0095] ties; fallback [-0.0021, +0.0095]; 240 cases |
| M4 | 120 | family 18, k = 4, anchored floored less orbit | [-0.0881, -0.0562] beats; fallback [-0.0899, -0.0577]; 238 cases | [-0.0887, -0.0570] beats; fallback [-0.0906, -0.0585]; 238 cases |
| M4 | 121 | family 19, k = 0, margin held less status quo | [-0.0672, -0.0376] beats; fallback [-0.0672, -0.0376]; 282 cases | [-0.0674, -0.0379] beats; fallback [-0.0674, -0.0379]; 282 cases |
| M4 | 122 | family 19, k = 0, margin held less equal split | [-0.0502, -0.0078] beats; fallback [-0.0502, -0.0078]; 282 cases | [-0.0502, -0.0080] beats; fallback [-0.0502, -0.0080]; 282 cases |
| M4 | 123 | claim | family 19, k = 0, margin held less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 282, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.0524 [-0.0672, -0.0376], within; by Hall's reader, the interval Student's | family 19, k = 0, margin held less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 282, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.0524 [-0.0674, -0.0379], within; by Hall's reader |
| M4 | 124 | family 19, k = 0, margin held less pymc-marketing | [-0.0532, -0.0007] beats; fallback [-0.0532, -0.0007]; 282 cases | [-0.0532, -0.0010] beats; fallback [-0.0532, -0.0010]; 282 cases |
| M4 | 125 | family 19, k = 0, margin held less orbit | [-0.1019, -0.0342] beats; fallback [-0.1019, -0.0342]; 282 cases | [-0.1020, -0.0347] beats; fallback [-0.1020, -0.0347]; 282 cases |
| M4 | 126 | family 19, k = 4, anchored floored less status quo | [-0.1669, -0.1339] beats; fallback [-0.1669, -0.1339]; 282 cases | [-0.1674, -0.1345] beats; fallback [-0.1674, -0.1345]; 282 cases |
| M4 | 127 | family 19, k = 4, anchored floored less equal split | [-0.1474, -0.1064] beats; fallback [-0.1474, -0.1064]; 282 cases | [-0.1481, -0.1073] beats; fallback [-0.1481, -0.1073]; 282 cases |
| M4 | 128 | claim | family 19, k = 4, anchored floored less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 282, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.1504 [-0.1669, -0.1339], within; by Hall's reader, the interval Student's | family 19, k = 4, anchored floored less meridian not compared: the rival failed on most worlds; 0 complete cases, the rival failed 282, the default 0, not compared in flat-meta, flat-pla, flat-tv; the status quo for a failed plan: -0.1504 [-0.1674, -0.1345], within; by Hall's reader |
| M4 | 129 | family 19, k = 4, anchored floored less pymc-marketing | [-0.0475, -0.0089] beats; fallback [-0.0475, -0.0089]; 282 cases | [-0.0478, -0.0095] beats; fallback [-0.0478, -0.0095]; 282 cases |
| M4 | 130 | family 19, k = 4, anchored floored less orbit | [-0.0377, -0.0090] beats; fallback [-0.0377, -0.0090]; 282 cases | [-0.0379, -0.0093] beats; fallback [-0.0379, -0.0093]; 282 cases |
| M4 | 131 | family 20, k = 0, margin held less status quo | [-0.1003, -0.0570] beats; fallback [-0.1003, -0.0570]; 240 cases | [-0.1004, -0.0574] beats; fallback [-0.1004, -0.0574]; 240 cases |
| M4 | 132 | family 20, k = 0, margin held less equal split | [-0.0578, -0.0115] beats; fallback [-0.0578, -0.0115]; 240 cases | [-0.0577, -0.0117] beats; fallback [-0.0577, -0.0117]; 240 cases |
| M4 | 133 | family 20, k = 0, margin held less meridian | [-0.0510, -0.0113] beats; fallback [-0.0510, -0.0113]; 240 cases | [-0.0516, -0.0120] beats; fallback [-0.0516, -0.0120]; 240 cases |
| M4 | 134 | family 20, k = 0, margin held less pymc-marketing | [-0.1117, -0.0439] beats; fallback [-0.1117, -0.0439]; 240 cases | [-0.1130, -0.0454] beats; fallback [-0.1130, -0.0454]; 240 cases |
| M4 | 135 | family 20, k = 0, margin held less orbit | [-0.0889, -0.0285] beats; fallback [-0.0889, -0.0285]; 240 cases | [-0.0900, -0.0299] beats; fallback [-0.0900, -0.0299]; 240 cases |
| M4 | 136 | family 20, k = 4, anchored floored less status quo | [-0.2312, -0.1896] beats; fallback [-0.2312, -0.1896]; 240 cases | [-0.2316, -0.1902] beats; fallback [-0.2316, -0.1902]; 240 cases |
| M4 | 137 | family 20, k = 4, anchored floored less equal split | [-0.1867, -0.1460] beats; fallback [-0.1867, -0.1460]; 240 cases | [-0.1874, -0.1469] beats; fallback [-0.1874, -0.1469]; 240 cases |
| M4 | 138 | family 20, k = 4, anchored floored less meridian | [-0.1217, -0.0959] beats; fallback [-0.1217, -0.0959]; 240 cases | [-0.1220, -0.0964] beats; fallback [-0.1220, -0.0964]; 240 cases |
| M4 | 139 | family 20, k = 4, anchored floored less pymc-marketing | [-0.0109, +0.0015] ties; fallback [-0.0109, +0.0015]; 240 cases | [-0.0110, +0.0013] ties; fallback [-0.0110, +0.0013]; 240 cases |
| M4 | 140 | family 20, k = 4, anchored floored less orbit | [-0.0874, -0.0546] beats; fallback [-0.0874, -0.0546]; 240 cases | [-0.0885, -0.0557] beats; fallback [-0.0885, -0.0557]; 240 cases |
| M4 | 141 | family 7, k = 0, margin held less status quo | [-0.0806, -0.0408] beats; fallback [-0.0806, -0.0408]; 252 cases | [-0.0806, -0.0411] beats; fallback [-0.0806, -0.0411]; 252 cases |
| M4 | 142 | family 7, k = 0, margin held less equal split | [-0.0580, -0.0173] beats; fallback [-0.0580, -0.0173]; 252 cases | [-0.0586, -0.0181] beats; fallback [-0.0586, -0.0181]; 252 cases |
| M4 | 143 | family 7, k = 0, margin held less meridian | [-0.0567, -0.0171] beats; fallback [-0.0567, -0.0171]; 252 cases | [-0.0567, -0.0174] beats; fallback [-0.0567, -0.0174]; 252 cases |
| M4 | 144 | family 7, k = 0, margin held less pymc-marketing | [-0.1037, -0.0412] beats; fallback [-0.1037, -0.0412]; 252 cases | [-0.1039, -0.0418] beats; fallback [-0.1039, -0.0418]; 252 cases |
| M4 | 145 | family 7, k = 0, margin held less orbit | [-0.1357, -0.0696] beats; fallback [-0.1357, -0.0696]; 252 cases | [-0.1356, -0.0700] beats; fallback [-0.1356, -0.0700]; 252 cases |
| M4 | 146 | family 7, k = 1, anchored floored less status quo | [-0.1588, -0.1175] beats; fallback [-0.1588, -0.1175]; 252 cases | [-0.1591, -0.1180] beats; fallback [-0.1591, -0.1180]; 252 cases |
| M4 | 147 | family 7, k = 1, anchored floored less equal split | [-0.1395, -0.0905] beats; fallback [-0.1395, -0.0905]; 252 cases | [-0.1401, -0.0914] beats; fallback [-0.1401, -0.0914]; 252 cases |
| M4 | 148 | family 7, k = 1, anchored floored less meridian | [-0.0826, -0.0526] beats; fallback [-0.0826, -0.0526]; 252 cases | [-0.0823, -0.0526] beats; fallback [-0.0823, -0.0526]; 252 cases |
| M4 | 149 | family 7, k = 1, anchored floored less pymc-marketing | [-0.0293, -0.0001] beats; fallback [-0.0293, -0.0001]; 252 cases | [-0.0304, -0.0012] beats; fallback [-0.0304, -0.0012]; 252 cases |
| M4 | 150 | family 7, k = 1, anchored floored less orbit | [-0.0638, -0.0304] beats; fallback [-0.0638, -0.0304]; 252 cases | [-0.0640, -0.0308] beats; fallback [-0.0640, -0.0308]; 252 cases |
| M4 | 183 | claim | losses by Holm's step-down at familywise 0.025 over 148 comparisons: family 0 k 4 pymc-marketing, family 3 k 4 pymc-marketing, family 4 k 0 orbit, family 4 k 0 pymc-marketing, family 6 k 4 pymc-marketing | losses by Holm's step-down at familywise 0.025 over the 128 claimed comparisons, the 20 not claimed left out: family 0 k 4 pymc-marketing, family 3 k 4 pymc-marketing, family 6 k 4 pymc-marketing |
| M4 | 198 | secondary | family 17, k = 0: the best plan less the status quo -0.0192 [-0.0204, -0.0181] on 240 worlds; meridian less the status quo +0.4604 [+0.4309, +0.4899] on 240 worlds | family 17, k = 0: the best plan less the status quo -0.0192 [-0.0192, -0.0192] on 120 cases, 120 of them each a seed's worlds at their mean; meridian less the status quo +0.4604 [+0.4202, +0.5006] on 120 cases, 120 of them each a seed's worlds at their mean |
| M4 | 204 | recorded | reported regardless, outside the claim and Holm's list: each recorded arm less every rival, and the default above rung 0 less stacked, regret per euro on the complete cases, unadjusted | reported regardless, outside the claim and Holm's list: each recorded arm less every rival, and the default above rung 0 less stacked, regret per euro on the complete cases, each by its paired 95 % Student-t interval and that interval's sign, whatever reader the claim reads, unadjusted |
| M4 | 1205 | family 17, k = 0, margin less status quo | [+0.4087, +0.4755] loses to; 240 cases | [+0.4419, +0.4423] loses to; 120 cases |
| M4 | 1206 | family 17, k = 0, margin less equal split | [+0.2156, +0.2956] loses to; 240 cases | [+0.2554, +0.2557] loses to; 120 cases |
| M4 | 1207 | family 17, k = 0, margin less meridian | [-0.0612, +0.0247] ties; 240 cases | [-0.0585, +0.0219] ties; 120 cases |
| M4 | 1208 | family 17, k = 0, margin less pymc-marketing | [+0.4065, +0.4742] loses to; 240 cases | [+0.4390, +0.4417] loses to; 120 cases |
| M4 | 1209 | family 17, k = 0, margin less orbit | [+0.2426, +0.3152] loses to; 240 cases | [+0.2489, +0.3089] loses to; 120 cases |
| M4 | 1210 | family 17, k = 0, margin guarded less status quo | [+0.4087, +0.4755] loses to; 240 cases | [+0.4419, +0.4423] loses to; 120 cases |
| M4 | 1211 | family 17, k = 0, margin guarded less equal split | [+0.2156, +0.2956] loses to; 240 cases | [+0.2554, +0.2557] loses to; 120 cases |
| M4 | 1212 | family 17, k = 0, margin guarded less meridian | [-0.0612, +0.0247] ties; 240 cases | [-0.0585, +0.0219] ties; 120 cases |
| M4 | 1213 | family 17, k = 0, margin guarded less pymc-marketing | [+0.4065, +0.4742] loses to; 240 cases | [+0.4390, +0.4417] loses to; 120 cases |
| M4 | 1214 | family 17, k = 0, margin guarded less orbit | [+0.2426, +0.3152] loses to; 240 cases | [+0.2489, +0.3089] loses to; 120 cases |
| M4 | 1215 | family 17, k = 0, margin ranged less status quo | [+0.0286, +0.0489] loses to; 240 cases | [+0.0328, +0.0448] loses to; 120 cases |
| M4 | 1216 | family 17, k = 0, margin ranged less equal split | [-0.1638, -0.1317] beats; 240 cases | [-0.1537, -0.1417] beats; 120 cases |
| M4 | 1217 | family 17, k = 0, margin ranged less meridian | [-0.4519, -0.3913] beats; 240 cases | [-0.4619, -0.3813] beats; 120 cases |
| M4 | 1218 | family 17, k = 0, margin ranged less pymc-marketing | [+0.0262, +0.0478] loses to; 240 cases | [+0.0308, +0.0433] loses to; 120 cases |
| M4 | 1219 | family 17, k = 0, margin ranged less orbit | [-0.1500, -0.0989] beats; 240 cases | [-0.1544, -0.0945] beats; 120 cases |
| M4 | 1220 | family 17, k = 0, margin curved less status quo | [+0.0270, +0.0439] loses to; 240 cases | [+0.0322, +0.0387] loses to; 120 cases |
| M4 | 1221 | family 17, k = 0, margin curved less equal split | [-0.1659, -0.1362] beats; 240 cases | [-0.1543, -0.1478] beats; 120 cases |
| M4 | 1222 | family 17, k = 0, margin curved less meridian | [-0.4552, -0.3947] beats; 240 cases | [-0.4655, -0.3844] beats; 120 cases |
| M4 | 1223 | family 17, k = 0, margin curved less pymc-marketing | [+0.0246, +0.0428] loses to; 240 cases | [+0.0298, +0.0376] loses to; 120 cases |
| M4 | 1224 | family 17, k = 0, margin curved less orbit | [-0.1539, -0.1017] beats; 240 cases | [-0.1584, -0.0971] beats; 120 cases |
| M4 | 1225 | family 17, k = 0, margin curved noise less status quo | [+0.1092, +0.1687] loses to; 240 cases | [+0.0993, +0.1787] loses to; 120 cases |
| M4 | 1226 | family 17, k = 0, margin curved noise less equal split | [-0.0798, -0.0153] beats; 240 cases | [-0.0873, -0.0079] beats; 120 cases |
| M4 | 1227 | family 17, k = 0, margin curved noise less meridian | [-0.3567, -0.2861] beats; 240 cases | [-0.3687, -0.2741] beats; 120 cases |
| M4 | 1228 | family 17, k = 0, margin curved noise less pymc-marketing | [+0.1073, +0.1671] loses to; 240 cases | [+0.0976, +0.1768] loses to; 120 cases |
| M4 | 1229 | family 17, k = 0, margin curved noise less orbit | [-0.0535, +0.0050] ties; 240 cases | [-0.0596, +0.0111] ties; 120 cases |
| M4 | 1230 | family 17, k = 0, ridge less status quo | [+0.0812, +0.1247] loses to; 240 cases | [+0.0764, +0.1295] loses to; 120 cases |
| M4 | 1231 | family 17, k = 0, ridge less equal split | [-0.1073, -0.0598] beats; 240 cases | [-0.1101, -0.0570] beats; 120 cases |
| M4 | 1232 | family 17, k = 0, ridge less meridian | [-0.3917, -0.3232] beats; 240 cases | [-0.4018, -0.3130] beats; 120 cases |
| M4 | 1233 | family 17, k = 0, ridge less pymc-marketing | [+0.0794, +0.1230] loses to; 240 cases | [+0.0748, +0.1276] loses to; 120 cases |
| M4 | 1234 | family 17, k = 0, ridge less orbit | [-0.0939, -0.0267] beats; 240 cases | [-0.1000, -0.0206] beats; 120 cases |
| M4 | 1235 | family 17, k = 0, chc less status quo | [+0.0079, +0.0191] loses to; 240 cases | [+0.0086, +0.0183] loses to; 120 cases |
| M4 | 1236 | family 17, k = 0, chc less equal split | [-0.1816, -0.1644] beats; 240 cases | [-0.1779, -0.1682] beats; 120 cases |
| M4 | 1237 | family 17, k = 0, chc less meridian | [-0.4774, -0.4164] beats; 240 cases | [-0.4879, -0.4059] beats; 120 cases |
| M4 | 1238 | family 17, k = 0, chc less pymc-marketing | [+0.0062, +0.0172] loses to; 240 cases | [+0.0066, +0.0169] loses to; 120 cases |
| M4 | 1239 | family 17, k = 0, chc less orbit | [-0.1771, -0.1224] beats; 240 cases | [-0.1802, -0.1193] beats; 120 cases |
| M4 | 1240 | family 17, k = 0, chc cvar 0.1 vs equal less status quo | [+0.0218, +0.0333] loses to; 240 cases | [+0.0221, +0.0330] loses to; 120 cases |
| M4 | 1241 | family 17, k = 0, chc cvar 0.1 vs equal less equal split | [-0.1659, -0.1520] beats; 240 cases | [-0.1644, -0.1535] beats; 120 cases |
| M4 | 1242 | family 17, k = 0, chc cvar 0.1 vs equal less meridian | [-0.4629, -0.4027] beats; 240 cases | [-0.4730, -0.3926] beats; 120 cases |
| M4 | 1243 | family 17, k = 0, chc cvar 0.1 vs equal less pymc-marketing | [+0.0203, +0.0313] loses to; 240 cases | [+0.0203, +0.0313] loses to; 120 cases |
| M4 | 1244 | family 17, k = 0, chc cvar 0.1 vs equal less orbit | [-0.1631, -0.1082] beats; 240 cases | [-0.1655, -0.1058] beats; 120 cases |
| M4 | 1245 | family 17, k = 4, margin less status quo | [+0.4087, +0.4755] loses to; 240 cases | [+0.4419, +0.4423] loses to; 120 cases |
| M4 | 1246 | family 17, k = 4, margin less equal split | [+0.2156, +0.2956] loses to; 240 cases | [+0.2554, +0.2557] loses to; 120 cases |
| M4 | 1247 | family 17, k = 4, margin less meridian | [+0.3837, +0.4545] loses to; 240 cases | [+0.4137, +0.4246] loses to; 120 cases |
| M4 | 1248 | family 17, k = 4, margin less pymc-marketing | [+0.3862, +0.4392] loses to; 240 cases | [+0.4089, +0.4165] loses to; 120 cases |
| M4 | 1249 | family 17, k = 4, margin less orbit | [+0.3418, +0.4145] loses to; 240 cases | [+0.3640, +0.3924] loses to; 120 cases |
| M4 | 1250 | family 17, k = 4, margin guarded less status quo | [+0.4087, +0.4755] loses to; 240 cases | [+0.4419, +0.4423] loses to; 120 cases |
| M4 | 1251 | family 17, k = 4, margin guarded less equal split | [+0.2156, +0.2956] loses to; 240 cases | [+0.2554, +0.2557] loses to; 120 cases |
| M4 | 1252 | family 17, k = 4, margin guarded less meridian | [+0.3837, +0.4545] loses to; 240 cases | [+0.4137, +0.4246] loses to; 120 cases |
| M4 | 1253 | family 17, k = 4, margin guarded less pymc-marketing | [+0.3862, +0.4392] loses to; 240 cases | [+0.4089, +0.4165] loses to; 120 cases |
| M4 | 1254 | family 17, k = 4, margin guarded less orbit | [+0.3418, +0.4145] loses to; 240 cases | [+0.3640, +0.3924] loses to; 120 cases |
| M4 | 1255 | family 17, k = 4, margin ranged less status quo | [+0.0286, +0.0489] loses to; 240 cases | [+0.0328, +0.0448] loses to; 120 cases |
| M4 | 1256 | family 17, k = 4, margin ranged less equal split | [-0.1638, -0.1317] beats; 240 cases | [-0.1537, -0.1417] beats; 120 cases |
| M4 | 1257 | family 17, k = 4, margin ranged less meridian | [+0.0032, +0.0285] loses to; 240 cases | [+0.0077, +0.0239] loses to; 120 cases |
| M4 | 1258 | family 17, k = 4, margin ranged less pymc-marketing | [+0.0024, +0.0164] loses to; 240 cases | [+0.0022, +0.0165] loses to; 120 cases |
| M4 | 1259 | family 17, k = 4, margin ranged less orbit | [-0.0412, -0.0091] beats; 240 cases | [-0.0399, -0.0103] beats; 120 cases |
| M4 | 1260 | family 17, k = 4, margin curved less status quo | [+0.0270, +0.0439] loses to; 240 cases | [+0.0322, +0.0387] loses to; 120 cases |
| M4 | 1261 | family 17, k = 4, margin curved less equal split | [-0.1659, -0.1362] beats; 240 cases | [-0.1543, -0.1478] beats; 120 cases |
| M4 | 1262 | family 17, k = 4, margin curved less meridian | [+0.0013, +0.0237] loses to; 240 cases | [+0.0061, +0.0189] loses to; 120 cases |
| M4 | 1263 | family 17, k = 4, margin curved less pymc-marketing | [+0.0015, +0.0106] loses to; 240 cases | [+0.0012, +0.0109] loses to; 120 cases |
| M4 | 1264 | family 17, k = 4, margin curved less orbit | [-0.0432, -0.0137] beats; 240 cases | [-0.0422, -0.0147] beats; 120 cases |
| M4 | 1265 | family 17, k = 4, margin curved noise less status quo | [+0.1092, +0.1687] loses to; 240 cases | [+0.0993, +0.1787] loses to; 120 cases |
| M4 | 1266 | family 17, k = 4, margin curved noise less equal split | [-0.0798, -0.0153] beats; 240 cases | [-0.0873, -0.0079] beats; 120 cases |
| M4 | 1267 | family 17, k = 4, margin curved noise less meridian | [+0.0861, +0.1459] loses to; 240 cases | [+0.0773, +0.1547] loses to; 120 cases |
| M4 | 1268 | family 17, k = 4, margin curved noise less pymc-marketing | [+0.0801, +0.1390] loses to; 240 cases | [+0.0688, +0.1503] loses to; 120 cases |
| M4 | 1269 | family 17, k = 4, margin curved noise less orbit | [+0.0428, +0.1073] loses to; 240 cases | [+0.0334, +0.1167] loses to; 120 cases |
| M4 | 1270 | family 17, k = 4, margin held less status quo | [+0.0000, +0.0000] ties; 240 cases | [+0.0000, +0.0000] ties; 120 cases |
| M4 | 1271 | family 17, k = 4, margin held less equal split | [-0.1931, -0.1799] beats; 240 cases | [-0.1865, -0.1865] beats; 120 cases |
| M4 | 1272 | family 17, k = 4, margin held less meridian | [-0.0281, -0.0178] beats; 240 cases | [-0.0284, -0.0175] beats; 120 cases |
| M4 | 1273 | family 17, k = 4, margin held less pymc-marketing | [-0.0373, -0.0215] beats; 240 cases | [-0.0332, -0.0256] beats; 120 cases |
| M4 | 1274 | family 17, k = 4, margin held less orbit | [-0.0761, -0.0517] beats; 240 cases | [-0.0781, -0.0497] beats; 120 cases |
| M4 | 1275 | family 17, k = 4, ridge less status quo | [+0.0812, +0.1247] loses to; 240 cases | [+0.0764, +0.1295] loses to; 120 cases |
| M4 | 1276 | family 17, k = 4, ridge less equal split | [-0.1073, -0.0598] beats; 240 cases | [-0.1101, -0.0570] beats; 120 cases |
| M4 | 1277 | family 17, k = 4, ridge less meridian | [+0.0575, +0.1024] loses to; 240 cases | [+0.0531, +0.1068] loses to; 120 cases |
| M4 | 1278 | family 17, k = 4, ridge less pymc-marketing | [+0.0519, +0.0951] loses to; 240 cases | [+0.0472, +0.0999] loses to; 120 cases |
| M4 | 1279 | family 17, k = 4, ridge less orbit | [+0.0136, +0.0645] loses to; 240 cases | [+0.0081, +0.0699] loses to; 120 cases |
| M4 | 1280 | family 17, k = 4, chc less status quo | [+0.0079, +0.0191] loses to; 240 cases | [+0.0086, +0.0183] loses to; 120 cases |
| M4 | 1281 | family 17, k = 4, chc less equal split | [-0.1816, -0.1644] beats; 240 cases | [-0.1779, -0.1682] beats; 120 cases |
| M4 | 1282 | family 17, k = 4, chc less meridian | [-0.0165, -0.0024] beats; 240 cases | [-0.0169, -0.0021] beats; 120 cases |
| M4 | 1283 | family 17, k = 4, chc less pymc-marketing | [-0.0255, -0.0063] beats; 240 cases | [-0.0221, -0.0097] beats; 120 cases |
| M4 | 1284 | family 17, k = 4, chc less orbit | [-0.0641, -0.0368] beats; 240 cases | [-0.0655, -0.0354] beats; 120 cases |
| M4 | 1285 | family 17, k = 4, chc cvar 0.1 vs equal less status quo | [+0.0218, +0.0333] loses to; 240 cases | [+0.0221, +0.0330] loses to; 120 cases |
| M4 | 1286 | family 17, k = 4, chc cvar 0.1 vs equal less equal split | [-0.1659, -0.1520] beats; 240 cases | [-0.1644, -0.1535] beats; 120 cases |
| M4 | 1287 | family 17, k = 4, chc cvar 0.1 vs equal less meridian | [-0.0015, +0.0107] ties; 240 cases | [-0.0020, +0.0112] ties; 120 cases |
| M4 | 1288 | family 17, k = 4, chc cvar 0.1 vs equal less pymc-marketing | [-0.0131, +0.0094] ties; 240 cases | [-0.0092, +0.0055] ties; 120 cases |
| M4 | 1289 | family 17, k = 4, chc cvar 0.1 vs equal less orbit | [-0.0495, -0.0232] beats; 240 cases | [-0.0511, -0.0216] beats; 120 cases |
| M4 | 1290 | family 17, k = 4, anchored less status quo | [+0.6382, +0.6664] loses to; 240 cases | [+0.6408, +0.6638] loses to; 120 cases |
| M4 | 1291 | family 17, k = 4, anchored less equal split | [+0.4468, +0.4847] loses to; 240 cases | [+0.4543, +0.4773] loses to; 120 cases |
| M4 | 1292 | family 17, k = 4, anchored less meridian | [+0.6135, +0.6452] loses to; 240 cases | [+0.6169, +0.6417] loses to; 120 cases |
| M4 | 1293 | family 17, k = 4, anchored less pymc-marketing | [+0.6112, +0.6345] loses to; 240 cases | [+0.6103, +0.6354] loses to; 120 cases |
| M4 | 1294 | family 17, k = 4, anchored less orbit | [+0.5704, +0.6063] loses to; 240 cases | [+0.5711, +0.6056] loses to; 120 cases |
| M4 | 1295 | family 17, k = 4, anchored curved less status quo | [+0.1245, +0.1835] loses to; 240 cases | [+0.1141, +0.1939] loses to; 120 cases |
| M4 | 1296 | family 17, k = 4, anchored curved less equal split | [-0.0640, -0.0011] beats; 240 cases | [-0.0724, +0.0074] ties; 120 cases |
| M4 | 1297 | family 17, k = 4, anchored curved less meridian | [+0.1006, +0.1614] loses to; 240 cases | [+0.0906, +0.1715] loses to; 120 cases |
| M4 | 1298 | family 17, k = 4, anchored curved less pymc-marketing | [+0.0952, +0.1539] loses to; 240 cases | [+0.0843, +0.1649] loses to; 120 cases |
| M4 | 1299 | family 17, k = 4, anchored curved less orbit | [+0.0592, +0.1209] loses to; 240 cases | [+0.0493, +0.1308] loses to; 120 cases |
| M4 | 1300 | family 17, k = 4, anchored held less status quo | [+0.0000, +0.0000] ties; 240 cases | [+0.0000, +0.0000] ties; 120 cases |
| M4 | 1301 | family 17, k = 4, anchored held less equal split | [-0.1931, -0.1799] beats; 240 cases | [-0.1865, -0.1865] beats; 120 cases |
| M4 | 1302 | family 17, k = 4, anchored held less meridian | [-0.0281, -0.0178] beats; 240 cases | [-0.0284, -0.0175] beats; 120 cases |
| M4 | 1303 | family 17, k = 4, anchored held less pymc-marketing | [-0.0373, -0.0215] beats; 240 cases | [-0.0332, -0.0256] beats; 120 cases |
| M4 | 1304 | family 17, k = 4, anchored held less orbit | [-0.0761, -0.0517] beats; 240 cases | [-0.0781, -0.0497] beats; 120 cases |
| M5 | 1 | family 1, k = 0, margin held less status quo | [-0.1844, -0.1076] beats; fallback [-0.1844, -0.1076]; 240 cases | [-0.1857, -0.1093] beats; fallback [-0.1857, -0.1093]; 240 cases |
| M5 | 2 | family 1, k = 0, margin held less equal split | [-0.1845, -0.1054] beats; fallback [-0.1845, -0.1054]; 240 cases | [-0.1875, -0.1083] beats; fallback [-0.1875, -0.1083]; 240 cases |
| M5 | 3 | family 1, k = 0, margin held less meridian | [-0.1123, -0.0470] beats; fallback [-0.1123, -0.0470]; 240 cases | [-0.1139, -0.0488] beats; fallback [-0.1139, -0.0488]; 240 cases |
| M5 | 4 | family 1, k = 0, margin held less pymc-marketing | [-0.1846, -0.0675] beats; fallback [-0.1846, -0.0675]; 240 cases | [-0.1870, -0.0703] beats; fallback [-0.1870, -0.0703]; 240 cases |
| M5 | 5 | family 1, k = 0, margin held less orbit | [-0.2381, -0.1179] beats; fallback [-0.2381, -0.1179]; 240 cases | [-0.2418, -0.1217] beats; fallback [-0.2418, -0.1217]; 240 cases |
| M5 | 6 | family 6, k = 0, margin held less status quo | [-0.1358, -0.0783] beats; fallback [-0.1358, -0.0783]; 240 cases | [-0.1364, -0.0792] beats; fallback [-0.1364, -0.0792]; 240 cases |
| M5 | 7 | family 6, k = 0, margin held less equal split | [-0.1241, -0.0763] beats; fallback [-0.1241, -0.0763]; 240 cases | [-0.1246, -0.0771] beats; fallback [-0.1246, -0.0771]; 240 cases |
| M5 | 8 | family 6, k = 0, margin held less meridian | [-0.1063, -0.0542] beats; fallback [-0.1063, -0.0542]; 240 cases | [-0.1068, -0.0551] beats; fallback [-0.1068, -0.0551]; 240 cases |
| M5 | 9 | family 6, k = 0, margin held less pymc-marketing | [-0.3561, -0.2412] beats; fallback [-0.3561, -0.2412]; 240 cases | [-0.3587, -0.2442] beats; fallback [-0.3587, -0.2442]; 240 cases |
| M5 | 10 | family 6, k = 0, margin held less orbit | [-0.4579, -0.3344] beats; fallback [-0.4579, -0.3344]; 240 cases | [-0.4589, -0.3362] beats; fallback [-0.4589, -0.3362]; 240 cases |
| M5 | 11 | family 14, k = 0, margin held less status quo | [-0.4329, -0.2967] beats; fallback [-0.4329, -0.2967]; 240 cases | [-0.4372, -0.3012] beats; fallback [-0.4372, -0.3012]; 240 cases |
| M5 | 12 | family 14, k = 0, margin held less equal split | [-0.7319, -0.5704] beats; fallback [-0.7319, -0.5704]; 240 cases | [-0.7347, -0.5740] beats; fallback [-0.7347, -0.5740]; 240 cases |
| M5 | 13 | family 14, k = 0, margin held less meridian | [-0.2080, -0.0813] beats; fallback [-0.2080, -0.0813]; 240 cases | [-0.2146, -0.0869] beats; fallback [-0.2146, -0.0869]; 240 cases |
| M5 | 14 | family 14, k = 0, margin held less pymc-marketing | [-0.2293, -0.0961] beats; fallback [-0.2293, -0.0961]; 240 cases | [-0.2353, -0.1015] beats; fallback [-0.2353, -0.1015]; 240 cases |
| M5 | 15 | family 14, k = 0, margin held less orbit | [-0.4086, -0.2510] beats; fallback [-0.4086, -0.2510]; 240 cases | [-0.4122, -0.2551] beats; fallback [-0.4122, -0.2551]; 240 cases |
| M5 | 16 | family 15, k = 0, margin held less status quo | [-0.0232, -0.0170] beats; fallback [-0.0232, -0.0170]; 240 cases | [-0.0231, -0.0169] beats; fallback [-0.0231, -0.0169]; 240 cases |
| M5 | 17 | family 15, k = 0, margin held less equal split | [-0.0663, -0.0602] beats; fallback [-0.0663, -0.0602]; 240 cases | [-0.0662, -0.0601] beats; fallback [-0.0662, -0.0601]; 240 cases |
| M5 | 18 | family 15, k = 0, margin held less meridian | [-0.0356, -0.0235] beats; fallback [-0.0356, -0.0235]; 240 cases | [-0.0353, -0.0233] beats; fallback [-0.0353, -0.0233]; 240 cases |
| M5 | 19 | family 15, k = 0, margin held less pymc-marketing | [+0.0186, +0.0285] loses to; fallback [+0.0154, +0.0251]; 222 cases | [+0.0185, +0.0284] loses to; fallback [+0.0153, +0.0250]; 222 cases |
| M5 | 20 | family 15, k = 0, margin held less orbit | [-0.0333, -0.0192] beats; fallback [-0.0333, -0.0192]; 240 cases | [-0.0334, -0.0194] beats; fallback [-0.0334, -0.0194]; 240 cases |
| M5 | 21 | family 15, k = 4, anchored floored less status quo | [-0.0836, -0.0784] beats; fallback [-0.0836, -0.0784]; 240 cases | [-0.0834, -0.0782] beats; fallback [-0.0834, -0.0782]; 240 cases |
| M5 | 22 | family 15, k = 4, anchored floored less equal split | [-0.1267, -0.1216] beats; fallback [-0.1267, -0.1216]; 240 cases | [-0.1265, -0.1213] beats; fallback [-0.1265, -0.1213]; 240 cases |
| M5 | 23 | family 15, k = 4, anchored floored less meridian | [+0.0296, +0.0353] loses to; fallback [+0.0296, +0.0353]; 240 cases | [+0.0297, +0.0353] loses to; fallback [+0.0297, +0.0353]; 240 cases |
| M5 | 24 | family 15, k = 4, anchored floored less pymc-marketing | [+0.0295, +0.0340] loses to; fallback [+0.0279, +0.0331]; 236 cases | [+0.0297, +0.0342] loses to; fallback [+0.0280, +0.0330]; 236 cases |
| M5 | 25 | family 15, k = 4, anchored floored less orbit | [+0.0292, +0.0343] loses to; fallback [+0.0292, +0.0343]; 240 cases | [+0.0294, +0.0346] loses to; fallback [+0.0294, +0.0346]; 240 cases |
| M5 | 43 | recorded | reported regardless, outside the claim and Holm's list: each recorded arm less every rival, and the default above rung 0 less stacked, regret per euro on the complete cases, unadjusted | reported regardless, outside the claim and Holm's list: each recorded arm less every rival, and the default above rung 0 less stacked, regret per euro on the complete cases, each by its paired 95 % Student-t interval and that interval's sign, whatever reader the claim reads, unadjusted |

## Alternatives considered

- **Printing Student's word beside Student's interval.** Rejected: the within and the level stay
  Hall's, as the pre-registrations declare, so the line would still part from itself: M3's family
  12 against `robyn tuned` is within δ by Hall's reader with a Student upper end above δ.
- **Holm's list over every comparison, with the claimed count beside it.** Rejected: the
  pre-registrations state the step-down over the claim's comparisons, and a comparison predicted to
  fail is not one of them. Its own line keeps its word and level.
- **Declaring the twins' pooling instead of reading by seed.** Rejected: the pooled reading's
  interval is too narrow for draws that are not independent, and a declaration does not mend it.
  Reading by seed changes no other family.
- **Reading the recorded arms by Hall's reader too.** Rejected for now: they have no margin and
  enter no verdict, and the frozen pre-registrations of M2 to M5 read them by Student's t. A later
  pre-registration may choose otherwise and say so.
- **Editing M2's to M5's pre-registrations to name the recorded arms' reader.** Rejected: each is
  stamped by its SHA-256 in the runs' declarations, and an edit would unmoor every record from the
  text it ran under.
