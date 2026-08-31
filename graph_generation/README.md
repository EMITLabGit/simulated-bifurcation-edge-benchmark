# Regenerating the problem instances

The benchmark graphs are **not** distributed with this repository (they total
about 3.4 GB). They are generated deterministically by `rudy`, so the generator
plus the seed list below reproduces them byte for byte.

## 1. Build rudy

`rudy` is Giovanni Rinaldi's rudimental graph generator. It is not redistributed
here; obtain and build it yourself:

    https://github.com/g-rinaldi/rudy

Place the resulting binary at:

    MAXCUT_datasets/Graph_Generation_Process/rudy.d/rudy        (Linux)
    MAXCUT_datasets\Graph_Generation_Process\rudy.d\rudy.exe    (Windows)

which is the path `../generate_graph.py` expects.

## 2. Generate the instance set

    python generate_course_grain_dataset.py

This writes `MAXCUT_datasets/Course_Grain/g<N>/g<N>_50_<seed>.txt`.

Equivalent single instance:

    python generate_graph.py -n 1000 -d 50 -s 6000

which invokes:

    rudy -rnd_graph <N> <density> <seed>

## 3. Parameters used in the paper

| Parameter | Value |
|---|---|
| Node counts `N` | 100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500 |
| Edge density | 50 (%) |
| Seeds | 6000, 6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6009 |

Ten seeds per size, one hundred instances total. Every reported quantity is a
mean over the ten seed graphs of its size.

`generate_course_grain_dataset.py` also lists `N = 5000`. That size was
generated during development but is **not** used in the paper, whose largest
reported size is 4500 nodes. The 5000-node instances are 75 MB each; omit that
entry unless you need them.

`generate_graph.sh` is the original shell driver, kept for reference.
`RUDY_README` is the README shipped with rudy, kept so the invocation syntax is
documented here.
