import os
import os.path
import sys
import itertools

if __name__ == '__main__':

    # Configuration (see train.py for further details)
    dataset_name_vec   = ["mnist"]  #Dataset: "mnist", "fashion", "hiragana", "emnist", "svhn"
    filter_classes_vec = ["None"]   #Filtered classes, e.g: None, [4,9]
    dim_z_vec          = [40]       #Dimensionality of the latent space
    distrib_type_vec   = ["gauss_full"]  #Prototype-distribution type: "gauss_full" (Default), "gauss_diag" , "mix_gf" (Gaussian Mixture)
    ae_type_vec        = ["cnn_32"] #"cnn_32" (for grayscale datasets), "color_cnn_32" (for svhn dataset)
    n_epochs_vec       = [10]       #Number of training epochs
    learning_rate_vec  = [0.001]    #Learning rate
    batch_size_vec     = [128]      #Batch size
    use_vae_vec        = [True]     #Wheter to use VAE (True) or AE (False)
    exp_idx_vec        = [0]        #Experiment index (for several runs)

    save_folder = "results/"  #Directory in which results will be saved

    MAIN_FILE   = "train.py"  #Path to the main script (from root directory)

    #Execute all the configurations
    for (
        dataset_name, filter_classes, dim_z, distrib_type, ae_type, 
        n_epochs, learning_rate, batch_size, use_vae, exp_idx
        )  in  itertools.product(
        dataset_name_vec, filter_classes_vec, dim_z_vec, distrib_type_vec, ae_type_vec,
        n_epochs_vec, learning_rate_vec, batch_size_vec, use_vae_vec, exp_idx_vec
        ):

        # Save directory
        save_dir  = save_folder
        save_dir += "%s_%s_%s_%s_%s_%s_%s_%s_%s_exp_%d/"%(dataset_name,
                                                        filter_classes,
                                                        dim_z,
                                                        distrib_type,
                                                        ae_type,
                                                        n_epochs,
                                                        learning_rate,
                                                        batch_size,
                                                        use_vae,
                                                        exp_idx)
        # Prepare command
        cmd = "python3 " + MAIN_FILE
        cmd = cmd + " --d "  + dataset_name
        cmd = cmd + " --fc " + filter_classes
        cmd = cmd + " --dimz " + str(dim_z)
        cmd = cmd + " --dist " + distrib_type
        cmd = cmd + " --ae " + ae_type
        cmd = cmd + " --epoc " + str(n_epochs)
        cmd = cmd + " --lr " + str(learning_rate)
        cmd = cmd + " --bs " + str(batch_size)
        cmd = cmd + " --vae "  + str(use_vae)
        cmd = cmd + " --s "    + save_dir
        cmd = cmd + " --exp "  + str(exp_idx)

        # Launch process
        print(cmd)
        os.system(cmd)

    print("Done!")

