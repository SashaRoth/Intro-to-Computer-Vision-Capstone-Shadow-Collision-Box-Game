Hey im sleepy so this is very slap-dash

IMPORTANT: SET "full_run" PARAMETER TO "False" BEFORE RUNNING ALL OF THESE: ELIMINATES UNNECESSARY PRINTS

1. parameter_sweep.sh
    Takes 6 image arguments (the development-stage images listed in the report) and performs
    the pipeline on each of them using a range of sigma and shift values. Prints results of the
    sweep in the terminal. Yes, it runs the pipeline 600 times. Yes, it takes 45min.

2. run_pipeline.sh
    Takes 16 image arguments (our entire dataset) and performs the pipeline with default parameters
    (chosen from the sweep). Prints results in terminal. Runs 16 times.

3. run_baseline.sh
    Takes 16 image arguments (our entire dataset) and performs the baseline with no blur and no shift. 
    Prints results in terminal. Runs 16 times.

4. The excel sheet: Claude-processed results of parameter_sweep (parameter sweep data, optimization)
    plus data I got myself from run_pipeline and run_baseline, for the results report.

    I RECOMMEND RUNNING THE LEAST-SQUARES FIT YOURSELF FOR THE "METHODS" SECTION TO PRODUCE A GRAPH JUSTIFYING
    OUR LINEAR FIT: THIS IS DESCRIBED IN THE "OPTIMIZATION" PAGE