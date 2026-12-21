# Large Kaggle outputs, stored as 20 MB parts
GitHub rejects files over 100 MB and large pushes stall, so each large file below is split into `<name>.partNN` pieces.
Rebuild one and verify (example):

    cat results/kaggle_enkf/enkf_notebook_output.zip.part* > results/kaggle_enkf/enkf_notebook_output.zip
    shasum -a 256 results/kaggle_enkf/enkf_notebook_output.zip   # compare with LARGE_FILES_SHA256.txt

Files: kaggle_enkf/enkf_notebook_output.zip, kaggle_channel/channel_notebook_output.zip, phase5/kaggle_notebook_output_full.zip,
kaggle_part3/part3_results_full.zip, kaggle_part3/atrium_la_sim_maps/la_results.npz, kaggle_part3/kaggle_notebook_output_full.zip.
