# How it works, in plain English

## The question

Max Verstappen and a Williams driver are easy to tell apart: the Red Bull is faster on the straights. That is the car, not the driver. Comparing two teammates removes the car, so anything left should be driving style.

## 1. Getting the laps (`data.py`)

For each event, we download both drivers' lap lists for every practice and qualifying session and keep only flying laps (see the README for the rules). Then we download the telemetry for those laps: speed, throttle, brake, gear, RPM and the car's x/y position.

Each lap is **resampled onto a distance grid**. We ask, "what was the speed 10% of the way round, 10.2%, 10.4%...?", and fill in between samples with a straight line (**interpolation**). Every lap becomes a 5 x 500 table of numbers.

> **Why not use time?** On a fast lap the car reaches turn 5 earlier. Using time, the same moment in the data would be a different place on the track.

## 2. The network (`model.py`)

A **1D CNN** slides small windows, 7 points wide, along the lap and learns which shapes matter. For example, "brake comes on, speed drops, throttle comes back late". The second layer combines those shapes into bigger ones.

**Global average pooling** then asks, "how much of each shape appeared anywhere in the lap?" That is why one model can work across different circuits.

It is deliberately tiny, about 12,000 numbers to learn. With a few thousand laps, a bigger network would **memorise** the laps instead of learning style. That is overfitting.

**Saliency** asks the trained network, "if this point of the lap were slightly different, how much would your answer change?" Drawing that on the track map shows which corners give the drivers away.

## 3. Training and testing (`train.py`)

- **Train:** practice laps.
- **Validation:** a fifth of practice sessions, held back. After each pass through the data we check them and keep the best version. This is **early stopping**.
- **Test:** qualifying laps, used once at the end.

**Standardising** puts speed (around 300) and brake (0 or 1) on the same scale. We compute the averages from training laps only. Otherwise information from the test laps would leak in.

**Balanced accuracy** averages "how often was driver A right" and "how often was driver B right". If 70% of laps were one driver's, always guessing that driver would score 70% on plain accuracy but only 50% here.

**Five seeds:** training is partly random, so we train five times and report the average and the range.

## Questions you could be asked

1. *Why test on qualifying and not on random laps?* Laps from the same session share track conditions, so random splits make the test too easy.
2. *Your model scores 90%. Is that driving style?* Look at the lap-time baseline first. If lap time alone gets 85%, most of the signal is pace.
3. *Why only teammates?* Different cars have different top speeds, which the network would learn instead of style.
