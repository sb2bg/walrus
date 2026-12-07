# Game Boy

![Libbet and the Magic Floor, drawn in the terminal](libbet.png)

An emulator of the original Game Boy in one Walrus file, drawn in the
terminal with colored half blocks (`▀`), two pixels to a character cell. It
runs at full speed, 59.7 frames a second.

It covers:

- the CPU, all 501 instructions with their cycle counts, interrupts and the HALT bug
- cartridges without banking and with MBC1, MBC3 (without its clock) and MBC5,
  with battery saves written next to the ROM
- the timer
- the picture processor, line by line: background, window and sprites, with
  their priorities, flips, palettes and 8x16 mode
- the joypad and serial port

There is no sound.

```bash
walrus examples/gameboy/gameboy.walrus game.gb
```

Arrows are the D-pad, X is A, Z is B, Enter is Start and Space is Select.
Q or Esc quits. The full-size picture needs a terminal of 160x73 characters
(shrink the font); smaller terminals get a half-size picture.
Terminals that support the kitty keyboard protocol (kitty, WezTerm, foot,
Ghostty, recent iTerm2) report key releases, so buttons are held exactly as
long as the keys; elsewhere a press holds its button for a sixth of a second.

Options:

| Option               | Effect                                                         |
| -------------------- | -------------------------------------------------------------- |
| `--small`, `--large` | half size (80x36 cells) or full size (160x72), instead of what fits |
| `--frames N`         | stop after N frames                                            |
| `--headless`         | emulate without drawing or reading keys                        |
| `--fast`             | run as fast as possible instead of at 60 frames a second       |
| `--press F:KEY,...`  | press keys at given frames, such as `120:enter,300:x`          |
| `--screenshot FILE`  | write the last frame as a PPM image                            |
| `--serial`           | print what the game sends over the serial port                 |

When it stops, it prints how fast it ran.

## Games

No ROMs come with Walrus. Free homebrew to try:

- [Libbet and the Magic Floor](https://github.com/pinobatch/libbet/releases)
  by Damian Yerrick (above), a puzzle game
- [Tobu Tobu Girl](https://tangramgames.dk/tobutobugirl/), a platformer
- [dmg-acid2](https://github.com/mattcurrie/dmg-acid2), a test of the
  picture processor, which this emulator draws pixel for pixel

## Tests

Blargg's test ROMs (in [retrio/gb-test-roms](https://github.com/retrio/gb-test-roms))
report over the serial port. `cpu_instrs`, `instr_timing` and `halt_bug`
pass:

```bash
walrus examples/gameboy/gameboy.walrus cpu_instrs.gb --headless --serial
```

## Speed

With the JIT, the emulator runs at about 14 times full speed with
`--headless`; the interpreter alone, with `--no-jit`, manages
about twice full speed. Drawing in the terminal costs little, since only the
cells that changed since the last frame are redrawn.
