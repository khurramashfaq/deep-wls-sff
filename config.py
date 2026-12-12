import torch

class Args:
    def __init__(self):

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.mode = 'train'  # 'train' or 'test' modes
        self.lr = 0.0001  # Learning Rate.
        self.batch_size = 2 # Training batch size
        self.epochs = 301  # Number of epochs for training
        self.weight_decay = 0.0001  # Weight decay for optimizer
        self.experiment_name = '_'  # Experiment name
        self.crop_size = 256

        self.restore_ckpt = False

        self.dataset = 'FT'

    def update_from_data_config(self, data_config):
        for attr, value in data_config.__dict__.items():
            setattr(self, attr, value)


class Data_Config:
    def __init__(self, dataset):
        self.dataset = dataset

        if  self.dataset == 'FT':
            self.data_path = "./data/FT"
            self.d_layers = torch.linspace(10, 100, steps=15)

        elif self.dataset == '':
             pass

def get_config(dataset='FT'):
    args = Args()
    data_config = Data_Config(dataset)
    args.update_from_data_config(data_config)
    return args
