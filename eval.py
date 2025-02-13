# %%
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from scipy import stats
import random
import sys
from utils import dataset_handler
from utils import visualizations
from utils import env_utils
from ProbPSENN import ProbPSENN, ProbPSENN_VAE
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
from utils import uncertainty_metrics as unc_metrics
# tfpd = tfp.distributions
# tfb  = tfp.bijectors
tf.random.set_seed(12345)
np.random.seed(12345)
random.seed(12345)

plt.rcParams["mathtext.fontset"] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'

# %%
## CONFIGURATION ###
####################

dataset_name = "mnist"   #Options: { "fashion", "hiragana" }
filter_classes = None    #Load the entire dataset
batch_size = 128         #Batch size
dim_z   = 40             #Dimensionality latent space
distrib_type = "gauss_full" #Type of distribution over the prototypes ('surrogate')
n_epochs = 100           #Number of training epochs
learning_rate = 0.001    #Learning rate
exp_idx = 0              #Experiment identifier

ae_type = "cnn_32"       #"cnn_32" (for grayscale datasets), "color_cnn_32" (for svhn dataset)
use_vae = True           #Wheter to use VAE (True) or AE (False)
res_root = "results/"    #Directory from which results will be loaded


#Configuration to enable running it as a regular script or as a notebook
if __name__ == '__main__' and not env_utils.is_local_env():
    OMIT_EXP_UNC   = "--omit_unc"  in sys.argv
    OMIT_LOAD_DATA = "--load_data" in sys.argv
    OMIT_OOD       = "--omit_ood"  in sys.argv
    LOCAL_ENV      = "--local_env" in sys.argv
else:
    OMIT_EXP_UNC=False  #If True, omits computing explanatory uncertainties
    OMIT_LOAD_DATA = False  #If True, loads dataset from a previously saved numpy file, otherwise from TF's pipeline
    OMIT_OOD = OMIT_EXP_UNC or False #If True, omits the OOD experiment. Will be set to True if OMIT_EXP_UNC=True
    LOCAL_ENV=True
    print("LOCAL_ENV")

# %%
## LOAD THE MODEL ###
#####################

path = "%s/%s_%s_%s_%s_%s_%s_%s_%s_%s_exp_%d/"%(
    res_root, dataset_name, str(filter_classes), dim_z, distrib_type, ae_type,
    n_epochs, learning_rate, batch_size, use_vae, exp_idx
)

print("Loading from", path)
if use_vae: model = ProbPSENN_VAE.load_model(path+"model/", "") #Load the model (VAE backbone)
else:       model = ProbPSENN.load_model(path+"model/", "")     #Load the model (AE backbone)
print("Model loaded!")

# %%
tf.random.set_seed(12345 + exp_idx)
np.random.seed(12345 + exp_idx)
random.seed(12345 + exp_idx)

# %%
#Temporary directory, to save the results
save_dir = "/tmp/"
save_img   = save_dir + "img/"
save_model = save_dir + "model/"
#Create required directories
Path(save_dir).mkdir(parents=True, exist_ok=True)
Path(save_img).mkdir(parents=True, exist_ok=True)
Path(save_model).mkdir(parents=True, exist_ok=True)

# %%
## DATASET CONFIGURATION ###
############################

flatten, resize32, onehot, preprocess = dataset_handler.get_load_configuration(dataset_name, ae_type)

valid_percentage = 10
train_percentage = 100-valid_percentage
split_config = ['train[0%%:%d%%]'%train_percentage, 'train[%d%%:]'%train_percentage, 'test']
print("Split config:", split_config)

ds_list, input_shape, n_classes = dataset_handler.load_dataset(
    dataset_name, batch_size, flatten, onehot, preprocess, filter_classes, split_config, resize32, valid_percentage
)

if len(split_config)==2:
    train_ds, test_ds = ds_list
elif len(split_config)==3:
    train_ds, valid_ds, test_ds = ds_list
else:
    sys.exit("Invalid split configuration")


#This should be optimized if larger datasets are used!
n_samples_train = len(list(train_ds.unbatch()))
n_samples_valid = len(list(valid_ds.unbatch()))  
n_samples_test  = len(list(test_ds.unbatch()))   
print("Train, validation, test:", n_samples_train, n_samples_valid, n_samples_test)

# Get the input shape channel-wise 
# This will be the same as input_shape, but not if the dataset has been flattened!
input_shape_full = dataset_handler.get_shape_full_channels(dataset_name, input_shape)

#Create an array with the appropriate labels for plotting (e.g., [4,9])
labels, labels_str = dataset_handler.get_and_adapt_labels(dataset_name, n_classes, filter_classes)
print("Labels:", labels_str)

# Get a color palette / vector
color_vec = visualizations.get_color_vec(n_classes)

n_prototypes=n_classes

n_batches = len(list(train_ds))

sample_size = 6000
examples, labels_examples = list(test_ds.unbatch().batch(sample_size))[0]



# %%
## GET A SUMMARY OF THE RESULTS ###
###################################

#Load the performance metrics
train_acc_final = np.load(path + "/train_acc_final.npy")
valid_acc_final = np.load(path + "/valid_acc_final.npy")
test_acc_final  = np.load(path + "/test_acc_final.npy")


# %%
n_inferences = 30

#Report accuracies
for _partition, _part_type in zip([train_ds, valid_ds, test_ds], ["train", "valid", "test"]):
    acc_score = tf.metrics.Accuracy()
    count_check = 0
    for x_batch, y_batch in _partition:
        cur_pred_distrib = model.get_pred_distrib(x_batch, n_samples=n_inferences, reduce_samples=True)
        acc_score.update_state(tf.argmax(y_batch, axis=1), cur_pred_distrib.mode())
        count_check += len(x_batch)
    cur_acc_final = acc_score.result() 
    print("Acc %s: %.5f" % (_part_type, cur_acc_final))
    if _part_type=="train": assert count_check==n_samples_train
    if _part_type=="valid": assert count_check==n_samples_valid
    if _part_type=="test":  assert count_check==n_samples_test

print("Loaded accuracies (train/valid/test):", train_acc_final, valid_acc_final, test_acc_final)

# %%
nx = 15
size = (6,2.5)
if dataset_name=="emnist": size = (10,6)
visualizations.plot_prototype_grid(nx, n_classes, model, input_shape_full, labels_str,
                                    size=size,
                                    savefile="%s/proto_samples.png" % (save_img),
                                    show=LOCAL_ENV)

# %%
nx = 10
plot_encoded = tf.identity(examples[0:nx])
plot_decoded = model.decoder(model.encode_data(examples[0:nx]))
if len(input_shape_full)==3:
    plot_encoded = dataset_handler.unnormalize_data(plot_encoded)
    plot_decoded = dataset_handler.unnormalize_data(plot_decoded)

visualizations.visualize_decodings_data(plot_encoded, plot_decoded, 
                                        save_name="%s/reconst.png" % (save_img),
                                        show=LOCAL_ENV,
                                        shape=input_shape_full)

# %%
# For 2-dimensional latent spaces, plot the learned space
if dim_z==2:
    encoded_examples = model.encode_data(examples)
    data_color = np.array(color_vec)[np.argmax(labels_examples, axis=1)]
        
    visualizations.plot_prototype_space_mixture(model.prototype_distrib, encoded_examples, data_color, color_vec, labels,
                                                data_alpha=0.05, title="Latent space", figsize=(4,2.5),
                                                savefile="%s/laten_density.pdf"%save_img, show=LOCAL_ENV)

else:
    encoded_examples = model.encode_data(examples)
    reduced_examples = TSNE(n_components=2, init='pca', learning_rate="auto").fit_transform(encoded_examples)
    data_color_tsne = np.array(color_vec)[np.argmax(labels_examples, axis=1)]
    visualizations.plot_latent_space_TSNE(reduced_examples, data_color_tsne, labels, color_vec, 
                                          savefile="%s/latent_tsne.png" % (save_img),
                                          size=(6,3), show=LOCAL_ENV)

# %%
## COMPUTE AND STORE THE PREDICTIONS FOR THE TEST SET ###
#########################################################
# For reproducibility, we fix again a random seed
tf.random.set_seed(12345)
np.random.seed(12345)
random.seed(12345)

test_sample_size = 10_000
input_data, input_data_labels = list(test_ds.unbatch().batch(test_sample_size))[0]

encoded_data = model.encode_data(input_data)
proto_sample = model.sample_prototypes(n_inferences)
prototype_distances    = model.compute_distance_vector_from_samples(encoded_data, proto_sample)
logits_, class_probs_  = model.classify_distances(prototype_distances)
pred_distrib           = model.prepare_output_distrib(logits_, class_probs_, reduce_samples=False)

input_data_ml_class = np.mean(pred_distrib.probs_parameter().numpy(), axis=1) #(n_data, n_classes)
input_data_ml_class = np.argmax(input_data_ml_class, axis=1) #(n_data)

# %%
## Prediction uncertainty measures  ###
#######################################
total_unc = unc_metrics.get_pred_entropy(pred_distrib.probs_parameter().numpy()) #Total
aleatoric_unc = unc_metrics.get_aleatoric_unc(pred_distrib.probs_parameter().numpy()) #Aleatoric
epistemic_unc = unc_metrics.get_epistemic_unc(pred_distrib.probs_parameter().numpy()) #Epistemic
max_unc_thr = -np.sum((np.ones(n_classes)/n_classes) * np.log((np.ones(n_classes)/n_classes))) #Max. unc. achievable, for reference

# %%
## Explanation uncertainty measures ###
#######################################

if not (OMIT_EXP_UNC):
    #ALEATORIC EXPLANATORY UNCERTAINTY
    tmp_pred_classes = class_probs_.numpy().mean(1).argmax(1) #(n_inputs)
    exp_aleat_unc = unc_metrics.overlap_index(prototype_distances, tmp_pred_classes, neval=1_000) #(n_data)

    #EPISTEMIC EXPLANATORY UNCERTAINTY
    train_eval_examples, train_eval_labels = list(train_ds.unbatch().batch(10_000))[0]
    train_eval_y = np.argmax(train_eval_labels.numpy(), axis=1)

    train_encoded_data = model.encode_data(train_eval_examples)
    train_prototype_distances = model.compute_distance_vector_from_samples(train_encoded_data, proto_sample) #(n_data, n_classes, n_proto_samp)

    train_dist_means = np.mean(train_prototype_distances.numpy(), axis=2) #(n_data, n_classes)
    train_dist_mins  = np.min(train_prototype_distances.numpy(),  axis=2) #(n_data, n_classes)

    train_class_means = [train_dist_means[train_eval_y==i,i] for i in range(n_classes)]
    train_class_mins  = [train_dist_mins[ train_eval_y==i,i] for i in range(n_classes)]

    class_crit = "distance"
    #class_crit = "class"
    dist_info = np.mean(prototype_distances.numpy(), axis=2) #(n_data, n_classes)
    class_info = class_probs_.numpy().mean(axis=1) #(n_data, n_classes)
    exp_epist_unc = unc_metrics.explanation_epistemic_unc(train_class_means, dist_info, class_crit, class_info)

    #ONLY EPISTEMIC EXPLANATORY UNCERTAINTY (i.e., substracting aleatoric expl. unc.)
    only_exp_epist_unc = exp_epist_unc - exp_aleat_unc
    only_exp_epist_unc = np.maximum(only_exp_epist_unc, 0)


    ############################################################################
    ### HISTOGRAMS SHOWING THE DISTRIBUTION OF THE EXPLANATORY UNCERTAINTIES ###
    ############################################################################
    hist_params = {'bins': 10, 'color':"#19437D", 'edgecolor':"black", 'alpha':1}
    tmp_title = dataset_handler.get_task_name_capitalized(dataset_name)
    plt.figure(figsize=(4, 2))
    plt.hist(exp_epist_unc, **hist_params)
    plt.grid(visible=True, which="major", linestyle="--", linewidth=0.5, color="gray", alpha=0.3)
    plt.grid(visible=True, which="minor", linestyle=":", linewidth=0.3, color="gray", alpha=0.3)
    plt.xlabel("Epistemic Uncertainty", fontsize=14, labelpad=5)
    plt.ylabel("Frequency", fontsize=14, labelpad=1)
    plt.title(tmp_title, fontsize=16, weight="bold", pad=1)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.savefig(f"{save_img}/hist_epist_indistrib_{dataset_name}.pdf", dpi=300, bbox_inches="tight")
    plt.show()
    ############################################################################




# %%
if not OMIT_OOD:

    ood_dataset_name = "fashion"
    #ood_dataset_name = "hiragana"

    ood_filter_classes = None
    ood_ds_list, ood_input_shape, ood_n_classes = dataset_handler.load_dataset(
        ood_dataset_name, batch_size, flatten, onehot, preprocess, ood_filter_classes, split_config, resize32, valid_percentage
    )

    if   len(split_config)==2: _, ood_test_ds = ood_ds_list
    elif len(split_config)==3: _, _, ood_test_ds = ood_ds_list
    else: sys.exit("Invalid split configuration")

    ood_n_samples_test  = len(list(ood_test_ds.unbatch()))   
    print("Num test samples:", ood_n_samples_test)

    ood_test_sample_size = 10_000
    ood_input_data, _ = list(ood_test_ds.unbatch().batch(ood_test_sample_size))[0]

    ood_encoded_data = model.encode_data(ood_input_data)
    #ood_proto_sample = model.sample_prototypes(n_inferences) #Use already sampled prototypes! (see above)
    ood_prototype_distances = model.compute_distance_vector_from_samples(ood_encoded_data, proto_sample)
    ood_logits_, ood_class_probs_  = model.classify_distances(ood_prototype_distances)
    ood_pred_distrib = model.prepare_output_distrib(ood_logits_, ood_class_probs_, reduce_samples=False)

    ood_input_data_ml_class = np.mean(ood_pred_distrib.probs_parameter().numpy(), axis=1) #(n_data, n_classes)
    ood_input_data_ml_class = np.argmax(ood_input_data_ml_class, axis=1) #(n_data)

    ood_dist_info  = np.mean(ood_prototype_distances.numpy(), axis=2) #(n_data, n_classes)
    ood_class_info = ood_class_probs_.numpy().mean(axis=1) #(n_data, n_classes)
    ood_exp_epist_unc = unc_metrics.explanation_epistemic_unc(train_class_means, ood_dist_info, class_crit, ood_class_info) #train means from the original dataset!

    # Histograms showing the distribution of the explanatory uncertainties 
    tmp_title = dataset_handler.get_task_name_capitalized(ood_dataset_name)
    plt.figure(figsize=(4, 2))
    plt.hist(ood_exp_epist_unc, **hist_params)
    plt.grid(visible=True, which="major", linestyle="--", linewidth=0.5, color="gray", alpha=0.3)
    plt.grid(visible=True, which="minor", linestyle=":", linewidth=0.3, color="gray", alpha=0.3)
    plt.xlabel("Epistemic Uncertainty", fontsize=14, labelpad=5)
    plt.ylabel("Frequency", fontsize=14, labelpad=1)
    plt.title(tmp_title, fontsize=16, weight="bold", pad=1)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.savefig(f"{save_img}/hist_epist_ood_{ood_dataset_name}.pdf", dpi=300, bbox_inches="tight")
    plt.show()


# %%
## EVALUATE THE UNCERTAINTY IN TWO-DIMENSIONAL LATENT SPACES ###
################################################################

if dim_z==2 and not (OMIT_EXP_UNC):
    nxx = 100
    xlims = [encoded_data[:,0].numpy().min(), encoded_data[:,0].numpy().max()]
    ylims = [encoded_data[:,1].numpy().min(), encoded_data[:,1].numpy().max()]
    xpoints = np.linspace(xlims[0], xlims[1], num=nxx)
    ypoints = np.linspace(ylims[0], ylims[1], num=nxx)
    gridpoints = np.vstack([[xx, yy] for xx in xpoints for yy in ypoints])


    gridpoints_tf = tf.Variable(np.array(gridpoints, dtype=np.float32))
    grid_prototype_distances = model.compute_distance_vector_from_samples(gridpoints_tf, proto_sample)
    grid_logits_, grid_class_probs_ = model.classify_distances(grid_prototype_distances)
    #grid_pred_distrib = model.prepare_output_distrib(grid_logits_, grid_class_probs_, reduce_samples=False)

    #Aleatoric explanatory uncertainty
    grid_tmp_pred_classes = grid_class_probs_.numpy().mean(1).argmax(1) #(n_inputs)
    grid_exp_aleat_unc = unc_metrics.overlap_index(grid_prototype_distances, grid_tmp_pred_classes, neval=1_000) #(n_data)

    #Epistemic uncertainty config.
    class_crit = "distance"
    #class_crit = "class"
    grid_dist_info = np.mean(grid_prototype_distances.numpy(), axis=2) #(n_data, n_classes)
    grid_class_info = grid_class_probs_.numpy().mean(axis=1) #(n_data, n_classes)
    grid_exp_epist_unc = unc_metrics.explanation_epistemic_unc(train_class_means, grid_dist_info, class_crit, grid_class_info)
    print(grid_exp_epist_unc)
    
    #ONLY EPISTEMIC UNCERTAINTY
    grid_only_exp_epist_unc = grid_exp_epist_unc - grid_exp_aleat_unc
    grid_only_exp_epist_unc = np.maximum(grid_only_exp_epist_unc, 0)

    figsize = (4, 2.5)
    bins = np.linspace(0,1,num=10+1)
    print(bins)

    # grid_levels_aleat = np.digitize(grid_exp_aleat_unc, bins, right=False)
    # grid_levels_epist = np.digitize(grid_exp_epist_unc, bins, right=False)
    # grid_levels_only_epist = np.digitize(grid_only_exp_epist_unc, bins, right=False)

    sel_levels_list = [grid_exp_aleat_unc, grid_exp_epist_unc, grid_only_exp_epist_unc]; sel_levels_str = "cont"

    cur_cmap = "Reds"; cmap_str = "reds"

    unc_save_summ = ["aleat", "epist", "only_epsist"]
    unc_titles = ["Aleatoric expl. uncertainty", 
                  "Epistemic expl. uncertainty", 
                  "Epistemic (non-aleatoric) expl. uncertainty"]

    for i_unc, sel_unc in enumerate(sel_levels_list):

        savefile = "%s/%s_%s_%s.pdf" % (save_img, unc_save_summ[i_unc], sel_levels_str, cmap_str)

        if not (sel_unc is None):
            sc = plt.scatter(gridpoints[:,0],gridpoints[:,1], s=3, c=sel_unc, cmap=cur_cmap, 
                             vmin=0, vmax=1, marker="s")
            cbar = plt.colorbar(sc, pad=0.01)
            cbar.ax.locator_params(nbins=10)

        cur_proto_dist = model.get_prototype_distrib()
        cur_proto_dist_std = cur_proto_dist.stddev().numpy()
        cur_proto_set  = cur_proto_dist.mode().numpy()
        data_alpha = 0.1
        if sel_unc is None:
            plt.scatter(encoded_data[:,0], encoded_data[:,1], s=2, color=data_color, alpha=data_alpha)

        #Plot contour lines
        x1_min, x2_min = np.min(gridpoints,axis=0) - 0.5
        x1_max, x2_max = np.max(gridpoints,axis=0) + 0.5
        x1 = np.linspace(x1_min, x1_max, 1000)
        x2 = np.linspace(x2_min, x2_max, 1000)
        X1, X2 = np.meshgrid(x1, x2)
        #contour_levels = np.linspace(0.01, 2, 5) #(1e-2, 10 ** (-0.8), 5) 
        contour_levels  = 4
        cur_proto_dist = model.prototype_distrib  #Note: this is the unbatched distribution!!
        q_densities = visualizations.get_density_values(cur_proto_dist.prob, X1, X2)
        for i_c in range(n_classes):
            #ax = plot_density_contours(q_densities[:,i_c].reshape(X1.shape), X1, X2,
            #                           {'levels': contour_levels, 'colors': color_vec[i_c], 'alpha': 0.6}, ax = ax)
            contour_kwargs = {'levels': contour_levels, 'colors': color_vec[i_c], 'alpha': 0.2}
            plt.contour(X1, X2, q_densities[:,i_c].reshape(X1.shape), **contour_kwargs)

        #Add class legends
        for i_c in range(n_classes):
            plt.scatter([], [], c = color_vec[i_c], label = labels[i_c])

        plt.title(unc_titles[i_unc], size=13)
        plt.xlim(xlims); plt.ylim(ylims)
        plt.gcf().set_size_inches(figsize)
        plt.savefig(savefile, dpi=300, bbox_inches="tight")
        plt.show()

    savefile = "%s/latent_space_unc.pdf" % (save_img)



# %%
## PREDICTIVE AND EXPLANATORY INFORMATION ###
#############################################

tf.random.set_seed(12345)
np.random.seed(12345)
random.seed(12345)

#Select the index of the input to be classified
if not (OMIT_LOAD_DATA):
    idx = 0
else:
    # #Alternatively, load specific test samples
    load_path = "input_samples_%s.npy"%(dataset_name)
    print("Loading data from:", load_path)
    load_imgs = np.load(load_path)
    load_imgs = load_imgs.reshape(-1,28*28)
    load_imgs = dataset_handler.normalize_data(load_imgs)
    #Sanity check (avoid if not needed for your data): Find the position in the initially loaded test set
    test_sel_idx = np.zeros(load_imgs.shape[0], dtype=int)
    for i, x in enumerate(load_imgs):
        dists_x = np.sum(np.abs(input_data.numpy()-x), axis=1)
        minidx = np.argmin(dists_x)
        test_sel_idx[i] = minidx
        assert dists_x[minidx]<1e-4, "Test image not found: min distance at %f"%dists_x[minidx]
    print("Visualizing loaded images:")
    visualizations.plot_array(input_data.numpy()[test_sel_idx].reshape(-1,28,28))
    idx = test_sel_idx[0]


### PLOT THE DISTRIBUTIONS OVER THE DISTANCES TO THE PROTOTYPES ###
fig, ax = plt.subplots(1,1,figsize=(4,2))
dist_means = np.mean(prototype_distances.numpy()[idx], axis=(1)) #mean distances to each class-prototype
cur_order = np.argsort(dist_means) #Get the order of the classes based on the mean distances, in increasing order
cur_show_many = 4  #Number of classes ("distance-distributions") to be displayed in the plot
for i in cur_order[0:cur_show_many]:
    cur_dist  = np.copy(prototype_distances[idx,i,:].numpy()) #Select all the distances to the current class-prototypes
    #label_str = "$\phi(e_x, \mathbf{r_{%d}})$" % (i) # - Class %d, labels[i]
    label_str = "$\mathbf{\delta_{x,%d}}$" % (i) # - Class %d, labels[i]
    sns.kdeplot(cur_dist, color=color_vec[i], label=label_str, fill=True, ax=ax) #Plot the distribution using a KDE
plt.xlabel("Distance", labelpad=0, size=13)
plt.ylabel("Density", labelpad=0, size=13)
plt.xticks(size=13)
plt.yticks(size=13)
plt.title("Distance distribution", size=13)
plt.legend(handletextpad=0.2, framealpha=0, fontsize=13, labelspacing=0.1)
plt.savefig("%s/distance_distrib.pdf"%save_img, dpi=300, bbox_inches='tight')
plt.show()

# %%
### PLOT THE PREDICTIVE VARIABILITY AS A BOXPLOT ###
bp = plt.boxplot(class_probs_[idx].numpy(), notch=True, patch_artist=True)
[bp['boxes'][i].set_facecolor(color_vec[i]) for i in range(n_classes)]
[patch.set(alpha=0.7) for i,patch in enumerate(bp['boxes'])]
[median.set_color('black') for median in bp['medians']]
plt.ylabel("Output probability", labelpad=0.7, size=13)
plt.xticks(np.arange(n_classes)+1, [s for s in labels_str], rotation=0)
#plt.xticks(np.arange(n_classes)+1, [s for s in range(len(labels_str))], rotation=0)
plt.xticks(size=13)
plt.yticks(size=13)
plt.title("Predictive variability", size=13)
plt.gcf().set_size_inches(3,2)
plt.savefig("%s/pred_var_boxplot.pdf"%save_img, dpi=300, bbox_inches='tight')
plt.show()

# %%
### PLOT THE PREDICTIVE VARIABILITY AS A BARPLOT ###
bp = plt.bar(np.arange(0,n_classes)+1, class_probs_[idx].numpy().mean(axis=0),
             color=color_vec, yerr=class_probs_[idx].numpy().std(axis=0), capsize=4)
plt.xticks(np.arange(0,n_classes), labels)
plt.ylabel("Output probability", labelpad=0.7, size=13)
plt.xticks(np.arange(n_classes)+1, [s for s in labels_str], rotation=0)
#plt.xticks(np.arange(n_classes)+1, [s for s in range(len(labels_str))], rotation=0)
plt.xticks(size=13)
plt.yticks(size=13)
plt.title("Predictive variability", size=13)
plt.gcf().set_size_inches(4,2)
plt.savefig("%s/pred_var_barplot.pdf"%save_img, dpi=300, bbox_inches='tight')
plt.show()

# %%

#Order
#prototype_distances --> shape=(n_data, n_class, n_inferences)
order_p_idxs = np.argsort(prototype_distances[idx,:,:], axis=1) #(n_class, n_inferences), sorted by "n_inferences"

all_proto_list = [ [] for i in range(n_classes) ] #List to append all the prototypes per class, in increasing order
all_proto_dist_list = [ [] for i in range(n_classes) ] #List to append all the distances per class, in incresing order
for i_tuple in range(n_inferences):
    for i in range(n_prototypes):
        #the 'i_tuple'-th prototype corresponding to the class 'y_i' is located at the position 'order_p_idxs[i, i_tuple]'
        cur_proto     = np.copy(proto_sample.numpy()[order_p_idxs[i,i_tuple], i, :])
        cur_dist      = np.copy(prototype_distances[idx][i, order_p_idxs[i,i_tuple]].numpy())
        cur_proto_dec = model.decoder(cur_proto[np.newaxis,...]).numpy().reshape(1,*input_shape_full)
        #store the information
        all_proto_list[i].append(cur_proto_dec[0])
        all_proto_dist_list[i].append(cur_dist)


num_imgs_plot = 5  #Number of prototypes to be shown, per class
#Configuration of the visualization
basic_dim = input_shape_full[0] #TODO: Generalize dimensions
#margin_h, margin_v = basic_dim+1, 4 #Use this for a diagonal arrangement
margin_h, margin_v = basic_dim+1, 0  #Use this for a horizontal arrangement
space_last_h, space_last_v = margin_h//4+1, margin_v//4+0  #Separate the last prototype

#Visualize the input
visualizations.visualize_img(input_data[idx].numpy().reshape(input_shape_full), save_name="%s/input.pdf"%save_img)

for i in cur_order:
    print("Prototypes corresponding to the class %d:"%i)
    images_to_plot = all_proto_list[i][0:(num_imgs_plot-1)][::-1] #Insert the first prototype images
    images_to_plot.insert(0, all_proto_list[i][-1]) #Insert the last prototype image
    
    dist_info_to_plot = all_proto_dist_list[i][0:(num_imgs_plot-1)][::-1] #Insert the first distances
    dist_info_to_plot.insert(0, all_proto_dist_list[i][-1]) #Insert the last distance
    dist_info_to_plot = np.round(dist_info_to_plot,3)
    #dist_info_to_plot = ["" for x in dist_info_to_plot]  #Omit the distances in the plot
    #guide_color = color_vec[i]  #Add a color guide to the set of prototypes of each class
    guide_color = None  #Omit the color guide
    visualizations.plot_expl_diagonal(images_to_plot, dist_info_to_plot, margin_h, margin_v, basic_dim,
                                      space_last_h, space_last_v, guide_color=guide_color,
                                      save_name="%s/protos_class_%d.pdf"%(save_img,labels[i]))

