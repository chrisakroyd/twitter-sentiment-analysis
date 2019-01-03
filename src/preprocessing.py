import pandas as pd
import tqdm
from sklearn.utils import shuffle
from src import util
# from src.util import concat_load_tsvs, Tokenizer, read_embeddings_file, create_vocab


def process_sent_140(path, params):
    df = pd.read_csv(path, names=['class', 'id', 'date', 'query', 'user', 'text'], encoding='latin-1', index_col=1)
    df['class'] = df['class'].replace({0: 'negative', 4: 'positive'})
    return process(df, params)


def process_semeval(data_dir, params):
    df = util.concat_load_tsvs(data_dir)
    return process(df, params)


def fit_and_extract(df, tokenizer, params):
    new_df = pd.DataFrame.from_items(
        [(name, pd.Series(data=None, dtype=series.dtype)) for name, series in df.iteritems()])
    rows = []
    for index, tweet in tqdm.tqdm(df.iterrows()):
        tweet['text'] = preprocessor.preprocess(tweet['text'])
        rows.append(tweet)
    new_df = new_df.append(rows)
    return new_df


def process(df, params):
    df = shuffle(df)
    df = df[:params.dataset_size]
    print('Loading Embeddings, this may take some time...')
    embedding_index = util.read_embeddings_file(params.embeddings_path)
    vocab = set([e for e, _ in embedding_index.items()])

    tokenizer = util.Tokenizer(max_words=params.max_words + 1,
                               max_chars=params.max_chars + 1,
                               vocab=vocab,
                               lower=False,
                               oov_token=params.oov_token,
                               char_limit=params.char_limit,
                               min_word_occurrence=params.min_word_occur,
                               min_char_occurrence=params.min_char_occur,
                               trainable_words=params.trainable_words,
                               filters=None)

    data, tokenizer = fit_and_extract(df, tokenizer, params)

    tokenizer.init()
    word_index = tokenizer.word_index
    char_index = tokenizer.char_index
    trainable_index = util.index_from_list(params.trainable_words)

    embedding_matrix = util.load_embedding_file(path=params.embeddings_path,
                                                word_index=word_index,
                                                embedding_dimensions=params.embed_dim,
                                                trainable_embeddings=params.trainable_words,
                                                embedding_index=embedding_index)

    trainable_matrix = util.generate_matrix(index=trainable_index, embedding_dimensions=params.embed_dim)
    char_matrix = util.generate_matrix(index=char_index, embedding_dimensions=params.char_dim)

    return df
