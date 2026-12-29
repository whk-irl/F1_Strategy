# Preparing the next race

The upcoming-race package and remaining-lap battery preview are research tools.
Battery charge and recovery must be supplied as assumptions; the public race feed
does not measure them. Current practice and qualifying summaries are descriptive
context and do not silently refit the model or become grid-penalty-aware forecasts.

Create a new, timestamped snapshot with an explicit UTC cutoff and sourced race
distance. For the December 6, 2026 Abu Dhabi Grand Prix, the official Formula 1
timetable specifies 58 laps. The prepared December 5 snapshot uses completed FP1,
FP2, FP3 and qualifying, and requests no target-race laps or classification.

```powershell
python -m scripts.prepare_next_race --as-of 2026-12-05T22:18:38Z --output runs/next-race --include-pace --race-laps 58 --distance-source https://www.formula1.com/en/latest/article/formula-1-etihad-airways-abu-dhabi-grand-prix-2026.5mmDojxBdiltjPgeIxAKOq
```

Use a new output directory for each refresh and set `PITWALL_NEXT_RACE` to it.
The loader checks identity, timestamps, file containment, checksums and completed
lap summaries. Race Center shows which pre-race snapshot is available.

The battery control stays inside Driver Focus. Choose the prepared upcoming race
or the selected replay/live race. For the latter, the preview starts after the
last completed lap, and an assumed next pit lap is interpreted in race-lap numbers.
It pauses replay to keep that context fixed. Changing race, driver, lap, flag,
pit plan or battery assumptions expires the result. Finished races cannot create
an extra final lap. Future laps are simulated green laps, with two idealized
reference cars; actual future flags, opponent responses and traffic are unknown.

Supply a verified `race-v3` checkpoint and its `training_summary.json` together
under `runs/race-policy-v3-seed-42`, or set `PITWALL_BATTERY_RUN`. Checkpoints and
raw timing remain generated local artifacts and do not ship in Git. Missing or
incompatible artifacts leave the preview unavailable. The interface never submits
race actions or displays assumed charge as measured telemetry.

The new race gate clears old evidence after pit stops, neutralization, missing or
invalid timing and absent/low prior recovery outside saturation. A previous high
recovery witness can survive when the battery starts or ends near full charge;
high charge alone never establishes it. Tyre risk remains cumulative, and
the preview's upper tyre bound rises to cover the selected effect. The legacy gate
remains available for reproducing older reports. This conservative behavior needs
paired evaluation; it does not imply a faster or promoted policy.
