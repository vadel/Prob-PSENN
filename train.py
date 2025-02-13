# %%
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

import random

import sys
import argparse
import ast
from utils import distributions
from utils import dataset_handler
from utils import visualizations
from utils import autoencoders
from utils import env_utils
from ProbPSENN import ProbPSENN,ProbPSENN_VAE

from pathlib import Path

from sklearn.manifold import TSNE
import time

tfpd = tfp.distributions
tfb  = tfp.bijectors

tf.random.set_seed(12345)
np.random.seed(12345)
random.seed(12345)

plt.rcParams["mathtext.fontset"] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'


# %%
#PARSE ARGUMENTS
if __name__ == '__main__':
    print("__main__")
    parser = argparse.ArgumentParser()
    parser.add_argument("-d",    "--d",    dest="dataset_name",   type=str,   help="Dataset name")
    parser.add_argument("-fc",   "--fc",   dest="filter_classes", type=str,   help="Classes to be filtered")
    parser.add_argument("-dimz", "--dimz", dest="dim_z",          type=int,   help="Latent space dimensionality")
    parser.add_argument("-dist", "--dist", dest="distrib_type",   type=str,   help="Prototype distribution family")
    parser.add_argument("-ae",   "--ae",   dest="ae_type",        type=str,   help="Autoencoder type")
    parser.add_argument("-epoc", "--epoc", dest="n_epochs",       type=int,   help="Training epochs")
    parser.add_argument("-lr",   "--lr",   dest="learning_rate",  type=float, help="Learning rate")
    parser.add_argument("-bs",   "--bs",   dest="batch_size",     type=int,   help="Batch size")
    parser.add_argument("-vae",  "--vae",  dest="use_vae",        type=str,   help="Use Variational AutoEncoder")
    parser.add_argument("-s",    "--s",    dest="save_dir",       type=str,   help="Results directory")
    parser.add_argument("-exp",  "--exp",  dest="exp_idx",        type=int,   help="Experiment index")
    args = parser.parse_args()
    
    #Name of the dataset to be loaded
    dataset_name = args.dataset_name
    print("Dataset:", dataset_name)
    
    #If None, all the classes will be loaded. If a list is passed, only the selected classes will be loaded.
    filter_classes = ast.literal_eval(args.filter_classes)
    print("Filter classes:", filter_classes)
    assert filter_classes is None or isinstance(filter_classes, list)
    
    #Dimensionality of the latent space
    dim_z = args.dim_z
    print("Dims latent space (dim_z):", dim_z)
    
    #Probability distribution family that will be used to model the prototypes.
    distrib_type = args.distrib_type
    print("Prototype distrib type:", distrib_type)
    
    #Type of VAE backbone
    ae_type = args.ae_type
    print("Autoencoder type:", ae_type)
    
    #Number of training epochs
    n_epochs = args.n_epochs
    print("Training epochs:", n_epochs)
    
    #Learning rate
    learning_rate = args.learning_rate
    print("Learning rate:", learning_rate)
    
    #Batch size
    batch_size = args.batch_size
    print("Batch size:", batch_size)    
    
    #Directory in which the results will be saved
    save_dir = args.save_dir
    print("Save dir:", save_dir)
    
    #Experiment identifier, in order to run several runs.
    #The index will be used to modify the random seed and ensure diversity.
    exp_idx = args.exp_idx
    print("Experiment index:", exp_idx)

    #If True, trains a VAE backbone. Otherwise, trains a vanilla AE
    use_vae = args.use_vae == "True"
    print("Use VAE:", use_vae)

    LOCAL_ENV = False #Set to False in order to reduce the verbosity of the process.

    time_start = time.time()



# %%
# Set random seeds based on the experiment index
tf.random.set_seed(12345 + exp_idx)
np.random.seed(12345 + exp_idx)
random.seed(12345 + exp_idx)


# %%
# Configure the result directories
save_img   = save_dir + "img/"
save_model = save_dir + "model/"
save_model_ckpt = save_dir + "ckpt/"

#Create required directories
Path(save_dir).mkdir(parents=True, exist_ok=True)
Path(save_img).mkdir(parents=True, exist_ok=True)
Path(save_model).mkdir(parents=True, exist_ok=True)
Path(save_model_ckpt).mkdir(parents=True, exist_ok=True)


# %%
#DATASET CONFIGURATION
flatten, resize32, onehot, preprocess = dataset_handler.get_load_configuration(dataset_name, ae_type)

# Specify train/validation percentages
valid_percentage = 10
train_percentage = 100-valid_percentage

split_config = ['train[0%%:%d%%]'%train_percentage,
                'train[%d%%:]'%train_percentage,
                'test']
print("Split config:", split_config)


# %%
ds_list, input_shape, n_classes = dataset_handler.load_dataset(
    dataset_name, batch_size, flatten, onehot, preprocess, filter_classes, split_config, resize32, valid_percentage
)


# %%
# Retrieve data partitions
if len(split_config)==2:
    train_ds, test_ds = ds_list
elif len(split_config)==3:
    train_ds, valid_ds, test_ds = ds_list
else:
    sys.exit("Invalid split configuration")

# Retrieve the number of samples in each partition
n_samples_train = len(list(train_ds.unbatch()))
n_samples_valid = len(list(valid_ds.unbatch()))  
n_samples_test  = len(list(test_ds.unbatch()))   
print("Train, validation, test:", n_samples_train, n_samples_valid, n_samples_test)


# %%
# Get the input shape channel-wise 
# This will be the same as input_shape, but not if the dataset has been flattened!
input_shape_full = dataset_handler.get_shape_full_channels(dataset_name, input_shape)


# %%
# Retrieve some samples from the validation set in for visualization and check purposes
#sample_size = 6000
#examples, labels_examples = list(valid_ds.unbatch().batch(sample_size))[0]
examples_valid, labels_valid = list(valid_ds.unbatch().batch(n_samples_valid))[0]



# %%
#Create an array with the appropriate labels for plotting
labels, labels_str = dataset_handler.get_and_adapt_labels(dataset_name, n_classes, filter_classes)
print("Labels:", labels_str)

# Get a color palette / vector
color_vec = visualizations.get_color_vec(n_classes)



# %%
# MODEL CONFIGURATION
# Initialize the autoencoder
if ae_type=="cnn_32":
    encoder, decoder = autoencoders.generate_cnn_vae_32x32(input_shape, dim_z, vae=use_vae)
elif ae_type=="color_cnn_32":
    encoder, decoder = autoencoders.generate_color_cnn_vae_32x32(input_shape, dim_z, vae=use_vae)
else:
    sys.exit("Supported AE types: [cnn_32, color_cnn_32]")
    
    
#Create a distribution that will serve as a basis to initialize the prototype distributions
prior = distributions.DiagonalGaussian(dim_z, 3.0)
proto_prior = prior.get_tfp_distribution()


# %%
# Number of prototypes.
# We use one prototype per class: R=(r1,...,rc) -- see the paper for further details
n_prototypes = n_classes


# %%
# CREATE THE ProbPSENN MODEL
if not use_vae:
    model = ProbPSENN(encoder, decoder, n_prototypes, dim_z, n_classes, proto_prior, distrib_type=distrib_type)
else:
    model = ProbPSENN_VAE(encoder, decoder, n_prototypes, dim_z, n_classes, proto_prior, distrib_type=distrib_type)
    


# %%
# Configure the optimizers
try:
    optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
except:
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)


# %%
# Number of batches
n_batches = len(list(train_ds))
print("Number of batches:", n_batches)


# %%
# Initialize auxiliary variables
nll_loss = 0.0 
rec_loss = 0.0 
int_loss = 0.0 
kl_loss  = 0.0

# Initialize a set of arrays to store the performance metrics
nll_vec_full,  \
kl_vec_full,   \
rec_vec_full,  \
int_vec_full,  \
acc_vec_full,  \
agg_acc_vec_full  = [np.zeros((n_epochs,n_batches)) for _ in range(6)]

# Validation metrics (only epoch-wise)
acc_vec_valid      = np.zeros(n_epochs)
agg_acc_vec_valid  = np.zeros(n_epochs)
acc_loss_valid     = np.zeros(n_epochs)
agg_acc_loss_valid = np.zeros(n_epochs)

# Configure number of model inferences / prototype-set samples
n_samples_train = 20   # number of samples (inferences) to be considered in each training step 
n_samples_agg_acc = 20 # number of samples (inferences) to compute the "aggregated" accuracy

# MAIN TRAINING LOOP
for epoch in range(n_epochs):
    #print("Epoch: %d" % epoch)
    start_epoch_time = time.time()    
    
    for i_batch, (x_data, y_data) in enumerate(train_ds):

        #TRAIN STEP                  
        train_comps  = ["proto", "enc", "dec"]
        loss_weights = {"nll": 1.0, "rec": 10.0, "r1": 0.0, "r2": 0.05, "kl": 0.05}
        final_loss, loss_dict = model.train_step_determ_as_prob(x_data,
                                                                y_data,
                                                                optimizer, 
                                                                n_samples_train, 
                                                                train_comps, 
                                                                loss_weights=loss_weights)
        nll_loss, rec_loss, int_loss = loss_dict["NLL"], loss_dict["REC"], loss_dict["INT"]
        if use_vae: kl_loss = loss_dict["KL"]
        
            
        #Measure the accuracy in the current batch
        cur_pred_distrib = model.get_pred_distrib(x_data, n_samples=1, reduce_samples=True)
        cur_acc   = model.compute_acc(cur_pred_distrib, y_data)

        cur_pred_distrib = model.get_pred_distrib(x_data, n_samples=n_samples_agg_acc, reduce_samples=True)
        cur_agg_acc = model.compute_acc(cur_pred_distrib, y_data)
            
        #Store the performance metrics in the current batch
        nll_vec_full[epoch, i_batch] = np.copy(nll_loss)
        rec_vec_full[epoch,i_batch]  = np.copy(rec_loss)
        int_vec_full[epoch,i_batch]  = np.copy(int_loss)
        kl_vec_full[epoch,i_batch]   = np.copy(kl_loss) #only for VAEs
        acc_vec_full[epoch, i_batch] = np.copy(cur_acc)
        agg_acc_vec_full[epoch, i_batch] = np.copy(cur_agg_acc)
            
    
    #COMPUTE THE ACCURACY ON A VALIDATION SET   
    #One-inference
    cur_pred_distrib     = model.get_pred_distrib(examples_valid, n_samples=1, reduce_samples=True)
    acc_vec_valid[epoch] = model.compute_acc(cur_pred_distrib, labels_valid)

    cur_pred_distrib     = model.get_pred_distrib(examples_valid, n_samples=1, reduce_samples=False)
    acc_loss_valid[epoch] = model.compute_nll(cur_pred_distrib, labels_valid, 1)

    #N-inferences
    cur_pred_distrib     = model.get_pred_distrib(examples_valid, n_samples=n_samples_agg_acc, reduce_samples=True)
    agg_acc_vec_valid[epoch] = model.compute_acc(cur_pred_distrib, labels_valid)

    cur_pred_distrib     = model.get_pred_distrib(examples_valid, n_samples=n_samples_agg_acc, reduce_samples=False)
    agg_acc_loss_valid[epoch] = model.compute_nll(cur_pred_distrib, labels_valid, n_samples_agg_acc)

    #Print info
    print("%d) Valid. acc (1) : %.6f || Valid. acc (%d): %.6f" % (epoch,
                                                                    acc_vec_valid[epoch], 
                                                                    n_samples_agg_acc,
                                                                    agg_acc_vec_valid[epoch]))
    print("Epoch time:", time.time() - start_epoch_time)
        
    
    #Images to monitor the process
    if epoch%1==0:                
        if LOCAL_ENV or epoch%50==0:
            #Sample several prototypes per class
            nx = 15
            size = (6,2.5)
            if dataset_name=="emnist": size = (10,6)
            visualizations.plot_prototype_grid(nx, n_classes, model, input_shape_full, labels_str,
                                               size=size,
                                               savefile="%s/proto_samples_epoch_%d.png" % (save_img, epoch),
                                               show=LOCAL_ENV)

        
            #Reconstruction
            plot_original = tf.identity(examples_valid[0:nx])
            plot_decoded = model.decoder(model.encode_data(examples_valid[0:nx]))
            if len(input_shape_full)==3:
                plot_original = dataset_handler.unnormalize_data(plot_original)
                plot_decoded  = dataset_handler.unnormalize_data(plot_decoded)

            visualizations.visualize_decodings_data(plot_original, plot_decoded, 
                                                    save_name="%s/reconst_epoch_%d.png" % (save_img, epoch),
                                                    show=LOCAL_ENV,
                                                    shape=input_shape_full)

    if (epoch % 100 == 0) and (epoch > 0):
        model.save_model(save_model_ckpt, "_%d"%epoch)




# %%
# GET A FINAL SUMMARY OF THE RESULTS

#### Progress by epochs
nll_by_epochs = np.mean(nll_vec_full[0:(epoch+1),:],axis=1)
rec_by_epochs = np.mean(rec_vec_full[0:(epoch+1),:],axis=1)
int_by_epochs = np.mean(int_vec_full[0:(epoch+1),:],axis=1)
kl_by_epochs  = np.mean(kl_vec_full[ 0:(epoch+1),:],axis=1)
plt.plot(nll_by_epochs, marker="o", label="NLL", markersize=4, markevery=1)
plt.plot(rec_by_epochs, marker="s", label="REC", markersize=3.5, markevery=1)
plt.plot(int_by_epochs, marker="*", label="INT", markersize=4, markevery=2)
if use_vae: plt.plot(kl_by_epochs, marker="x", label="KL", markersize=4, markevery=2, ls="--")
####
plt.xlabel("Epoch") ; plt.ylabel("Loss value")
plt.title("Weighted losses", fontsize=10)
n_col_leg = 3 if (not use_vae) else 4
plt.legend(loc='upper right', fontsize=9, handletextpad=0.1, ncol=n_col_leg, columnspacing=1)
plt.gcf().set_size_inches(4,2)
plt.savefig("%s/losses.png"%save_img, dpi=300, bbox_inches="tight")
plt.show() if LOCAL_ENV else plt.close()

# %%
#Training accuracy
acc_score = tf.metrics.Accuracy()
for x_train, y_train in train_ds:
    cur_pred_distrib = model.get_pred_distrib(x_train, n_samples=30, reduce_samples=True)
    acc_score.update_state(tf.argmax(y_train, axis=1), cur_pred_distrib.mode())
train_acc_final = acc_score.result() 
print("Acc train:", train_acc_final)

#Validation accuracy
acc_score = tf.metrics.Accuracy()
for x_valid, y_valid in valid_ds:
    cur_pred_distrib = model.get_pred_distrib(x_valid, n_samples=30, reduce_samples=True)
    acc_score.update_state(tf.argmax(y_valid, axis=1), cur_pred_distrib.mode())
valid_acc_final = acc_score.result() 
print("Acc valid:", valid_acc_final)

#Testing accuracy
acc_score = tf.metrics.Accuracy()
for x_test, y_test in test_ds:
    cur_pred_distrib = model.get_pred_distrib(x_test, n_samples=30, reduce_samples=True)
    acc_score.update_state(tf.argmax(y_test, axis=1), cur_pred_distrib.mode())
test_acc_final = acc_score.result() 
print("Acc test:", test_acc_final)


# %%
#Sample several prototypes per class
nx = 15
size = (9,9.5)
visualizations.plot_prototype_grid(nx, n_classes, model, input_shape_full, labels_str,
                                    savefile="%s/proto_samples.png"%save_img,
                                    size=size,  show=LOCAL_ENV)


# %%
#STORE THE PERFORMANCE SUMMARY
np.save(save_dir + "/train_acc_final.npy", train_acc_final)
np.save(save_dir + "/valid_acc_final.npy", valid_acc_final)
np.save(save_dir + "/test_acc_final.npy",  test_acc_final)


# %%
#SAVE THE MODEL!
model.save_model(save_model, "")


# %%
#Print the total time
if __name__ == '__main__' and not env_utils.is_local_env():
    time_end = time.time()
    print("Time elapsed:", time_end - time_start)
    
print("Job done!")

