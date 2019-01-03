from .src.util import namespace_json
from src.constants import FilePaths
from src.config import model_config
from src.preprocessing import process_semeval, process_sent_140

sent_140_path = './data/sent_140/training.1600000.processed.noemoticon.csv'
sem_eval_path = './data/sem_eval/full/'
sem_eval_2017_path = './data/sem_eval/2017_dataset/'


def preprocess(params):
    if params.data == 'sent_140':
        process_sent_140(sent_140_path, params)
    elif params.data == 'semeval_2017':
        process_semeval(sem_eval_2017_path, params)
    elif params.data == 'semeval':
        process_semeval(sem_eval_path, params)
    else:
        raise ValueError('Invalid dataset provided.')


if __name__ == '__main__':
    defaults = namespace_json(path=FilePaths.defaults.value)
    preprocess(model_config(defaults))
