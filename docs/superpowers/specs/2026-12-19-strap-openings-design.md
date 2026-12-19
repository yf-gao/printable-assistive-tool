# Strap openings: design

Date: 2026-12-19
Status: approved by the owner, 2026-12-19
Builds on: `2026-12-18-holder-generator-design.md` (the holder generator).
Size: a small change.

## Intent

A hook-and-loop strap threaded across the palm clip's open side keeps the
clip on the hand. The owner's toast clip has openings for one; the plain
clip, used for the worn test, has none. The holder generator should cut the
openings into any clip, so every holder can take a strap.

## Goals

- Cut one strap opening near the free end of the plate and one near the free
  end of the arm, through the band, so a strap can run across the C's open
  side.
- The openings are the toast clip's size: 18 mm across the band and 3 mm
  along it, for a 16 mm strap. *(Owner's decision.)*
- Nothing else in the holder fills or blocks an opening.
- On by default, with a way to turn it off.

## Non-goals

- The strap itself, a buckle or a hook.
- Wider straps. A 20 mm strap would leave about 1.5 mm of band beside the
  opening; widening the band's ends for it is later work.
- Holding forces on the strap (the holding check is still later work).

## Approaches considered

- **A. Use the toast clip, which already has openings.** No code; only
  clips that come with openings get them.
- **B. The generator cuts openings into any clip.** **Chosen by the owner.**

## How it works (my calls unless marked)

- **Where.** Each opening is centred 6 mm from the free end of its part
  (plate, arm), measured along the band, and across the middle of the band's
  width. It goes straight through its part along the part's own thickness, and
  only through that part, so the plate's opening never cuts the arm or the
  other way round. On the plain clip the plate ends at 40 mm and the arm at
  43.5 mm from the band's centre, so the openings sit near 34 and 37.5 mm;
  the toast clip's own opening in the plate is near 36 mm.
- **Kept clear.** The opening, and a space 4 mm deep on each side of its part
  (where the strap enters and leaves), are kept free of the pocket, the boss
  and the bridge, the same way the screw's knob room is. The openings are cut
  last, after the bridge is joined, so nothing can fill them. If keeping a
  strap space clear leaves the bridge too thin or cut off, the existing
  refusals apply and name it.
- **Clips that have their own openings.** The clip description gains
  `strap_openings = true | false`, default `true`. The toast clip's and the
  example band's descriptions say `false`, because they already have
  openings.
- **Too narrow.** If the band (after scaling) is narrower than the opening plus
  2.4 mm of wall on each side, no openings are cut and a warning says so:
  "The band is too narrow for the strap openings ({w:.1f} mm wide); none were
  cut." This is a warning, not a refusal, because the holder still works
  without a strap.
- **Turning it off.** A "strap openings" tick box in the interface's Holder
  group, on by default; `--no-strap-openings` on the command line; recorded
  in `holder.json` as `"strap_openings": true | false` with the number cut.
- **Settings** (`[holder]`, with rows in `docs/sources.md`):
  `strap_opening_length_mm = 18`, `strap_opening_width_mm = 3` (both the
  owner's toast clip, "estimate"), `strap_opening_inset_mm = 6` and
  `strap_room_mm = 4` (estimates).
- **Tests.** On the example band with `strap_openings = true` forced and on
  the plain clip: two openings of the right size in the right parts, nothing
  of the holder inside an opening or its strap space, the holder still one
  closed solid, and the same bytes twice. A too-narrow band gets the warning
  and no openings. Turning it off gives the holder as before, byte for byte.
- **Docs.** The README's holder section, `docs/files.md` (the new description
  field, the setting, the `holder.json` key) and a line in
  `docs/holder-validation.md`. The worn-test holders are regenerated with
  openings.

## Left to the builder

How a part's free end and its local thickness direction are found (the arm
curls at its end), and where the strap-space check lives.
