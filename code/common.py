import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader


def tokenize(sentence):
    return re.findall(r"<(?:pad|bos|eos)>|\w+|[^\w\s]", sentence.lower())


def render(tokens):
    return " ".join(tokens).replace(" .", ".").capitalize()


NOUNS = {
    "doctor": {"nom": "врач", "acc": "врача", "dat": "врачу"},
    "teacher": {"nom": "учитель", "acc": "учителя", "dat": "учителю"},
    "student": {"nom": "студент", "acc": "студента", "dat": "студенту"},
    "driver": {"nom": "водитель", "acc": "водителя", "dat": "водителю"},
    "writer": {"nom": "писатель", "acc": "писателя", "dat": "писателю"},
    "engineer": {"nom": "инженер", "acc": "инженера", "dat": "инженеру"},
    "actress": {"nom": "актриса", "acc": "актрису", "dat": "актрисе"},
    "nurse": {"nom": "медсестра", "acc": "медсестру", "dat": "медсестре"},
    "waitress": {"nom": "официантка", "acc": "официантку", "dat": "официантке"},
    "grandmother": {"nom": "бабушка", "acc": "бабушку", "dat": "бабушке"},
    "singer": {"nom": "певица", "acc": "певицу", "dat": "певице"},
    "artist": {"nom": "художница", "acc": "художницу", "dat": "художнице"},
}
VERBS = {
    "sees": ("видит", "acc"),
    "meets": ("встречает", "acc"),
    "helps": ("помогает", "dat"),
    "trusts": ("доверяет", "dat"),
}
CASE_NAMES = {"acc": "винительный", "dat": "дательный"}
CORPUS_SEED = 42
DEMO_GROUP = ("doctor", "teacher")


@dataclass(frozen=True)
class Example:
    source: str
    target: str
    subject: str
    verb: str
    object: str
    object_case: str
    group: tuple[str, str]
    alignment: tuple[tuple[str, str], ...]


def make_example(subject, verb, object_, group):
    russian_verb, object_case = VERBS[verb]
    alignment = (
        (subject, NOUNS[subject]["nom"]),
        (verb, russian_verb),
        (object_, NOUNS[object_][object_case]),
    )
    return Example(
        source=f"The {subject} {verb} the {object_}.",
        target=render([form for _, form in alignment] + ["."]),
        subject=subject,
        verb=verb,
        object=object_,
        object_case=object_case,
        group=group,
        alignment=alignment,
    )


corpus = {
    group: [
        make_example(subject, verb, object_, group)
        for verb in VERBS
        for subject, object_ in (group, group[::-1])
    ]
    for group in combinations(sorted(NOUNS), 2)
}

shuffled_groups = sorted(group for group in corpus if group != DEMO_GROUP)
random.Random(CORPUS_SEED).shuffle(shuffled_groups)
train_groups = shuffled_groups[:46]
val_groups = shuffled_groups[46:56]
test_groups = [DEMO_GROUP, *shuffled_groups[56:]]


def expand(groups):
    return [example for group in groups for example in corpus[group]]


train, val, test = map(expand, (train_groups, val_groups, test_groups))


def vocabulary(examples, side):
    return {token for example in examples for token in tokenize(getattr(example, side))}


def dictionary(train):
    form_counts = defaultdict(Counter)
    for example in train:
        for word, form in example.alignment:
            form_counts[word][form] += 1

    word_translations = {
        word: min(counts, key=lambda form: (-counts[form], form))
        for word, counts in form_counts.items()
    }

    def translate_word(token):
        return word_translations[token] if token.isalpha() else token

    def word_by_word(source):
        return render([translate_word(token) for token in tokenize(source) if token != "the"])

    return word_by_word


PAD, BOS, EOS = 0, 1, 2
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")
EMBEDDING_SIZE = 64
HIDDEN_SIZE = 128
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MODEL_SEED = 42
EPOCHS = 100
MAX_PREDICTIONS = 8

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

source_tokens = ["<pad>", *sorted(vocabulary(train, "source"))]
target_tokens = [*SPECIAL_TOKENS, *sorted(vocabulary(train, "target"))]
source_ids = {token: index for index, token in enumerate(source_tokens)}
target_ids = {token: index for index, token in enumerate(target_tokens)}


def encode_source(sentence):
    return torch.tensor([source_ids[token] for token in tokenize(sentence)])


def collate(examples):
    sources = [encode_source(example.source) for example in examples]
    targets = [
        torch.tensor([BOS, *[target_ids[token] for token in tokenize(example.target)], EOS])
        for example in examples
    ]
    lengths = torch.tensor([len(sentence) for sentence in sources])
    source = pad_sequence(sources, batch_first=True, padding_value=PAD)
    target = pad_sequence(targets, batch_first=True, padding_value=PAD)
    return source, lengths, target


class Seq2Seq(nn.Module):
    def __init__(self, source_size, target_size, embedding_size, hidden_size):
        super().__init__()
        self.source_embedding = nn.Embedding(source_size, embedding_size, padding_idx=PAD)
        self.target_embedding = nn.Embedding(target_size, embedding_size, padding_idx=PAD)
        self.encoder = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.decoder = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, target_size)

    def encode(self, source, lengths):
        embedded = self.source_embedding(source)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, state = self.encoder(packed)
        return state

    def decode(self, tokens, state):
        decoded, state = self.decoder(self.target_embedding(tokens), state)
        return self.output(decoded), state


def batch_loss(model, source, lengths, target):
    state = model.encode(source, lengths)
    logits, _ = model.decode(target[:, :-1], state)
    expected = target[:, 1:]
    loss = F.cross_entropy(
        logits.flatten(0, 1), expected.reshape(-1), ignore_index=PAD
    )
    return loss, expected.ne(PAD).sum().item()


def epoch_loss(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    token_total = 0
    with torch.set_grad_enabled(training):
        for source, lengths, target in loader:
            if training:
                optimizer.zero_grad()
            loss, count = batch_loss(model, source, lengths, target)
            if training:
                loss.backward()
                optimizer.step()
            loss_total += loss.item() * count
            token_total += count
    return loss_total / token_total


def fit(train, val, seed=MODEL_SEED):
    torch.manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(MODEL_SEED),
    )
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, collate_fn=collate)
    model = Seq2Seq(len(source_tokens), len(target_tokens), EMBEDDING_SIZE, HIDDEN_SIZE).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_loss = float("inf")

    history = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = epoch_loss(model, train_loader, optimizer)
        val_loss = epoch_loss(model, val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))
    model.load_state_dict(best_state)
    model.eval()
    for row in history:
        row["selected"] = row["epoch"] == best_epoch
    return model, history


@torch.inference_mode()
def gru_translate(model, source):
    encoded = encode_source(source).unsqueeze(0)
    state = model.encode(encoded, torch.tensor([encoded.shape[1]]))
    previous = torch.tensor([[BOS]])
    translation = []
    for _ in range(MAX_PREDICTIONS):
        logits, state = model.decode(previous, state)
        previous = logits.argmax(dim=-1)
        token_id = previous.item()
        if token_id == EOS:
            break
        translation.append(target_tokens[token_id])
    return render(translation)


noun_by_form = {
    form: (noun, case)
    for noun, forms in NOUNS.items()
    for case, form in forms.items()
}
assert len(noun_by_form) == sum(map(len, NOUNS.values()))


def score(example, translation):
    tokens = [token for token in tokenize(translation) if token.isalpha()]
    expected_roles = (example.subject, example.object)
    nouns = [noun_by_form[token] for token in tokens if token in noun_by_form]
    mentions = [(noun, case) for noun, case in nouns if noun in expected_roles]
    mentioned_nouns = tuple(noun for noun, _ in mentions)
    if Counter(mentioned_nouns) != Counter(expected_roles):
        return 0, 0

    cases = dict(mentions)
    correct_cases = int(
        cases[example.subject] == "nom" and cases[example.object] == example.object_case
    )

    verb, _ = VERBS[example.verb]
    if tokens.count(verb) != 1:
        return correct_cases, 0

    nominatives = [noun for noun, case in mentions if case == "nom"]
    if len(nominatives) == 1:
        return correct_cases, int(nominatives[0] == example.subject)

    if len(tokens) == 3 and tokens[1] == verb:
        return correct_cases, int(mentioned_nouns == expected_roles)
    return correct_cases, 0


def words(sentence):
    return [t for t in tokenize(sentence) if t.isalpha()]


def evaluate(model, word_by_word):
    rows = []
    for example in test:
        baseline = word_by_word(example.source)
        gru = gru_translate(model, example.source)
        baseline_cases, baseline_roles = score(example, baseline)
        gru_cases, gru_roles = score(example, gru)
        rows.append({
            "source": example.source,
            "target": example.target,
            "subject": example.subject,
            "verb": example.verb,
            "object": example.object,
            "object_case": example.object_case,
            "baseline": baseline,
            "gru": gru,
            "baseline_cases": baseline_cases,
            "baseline_roles": baseline_roles,
            "gru_cases": gru_cases,
            "gru_roles": gru_roles,
            "baseline_exact": int(words(baseline) == words(example.target)),
            "gru_exact": int(words(gru) == words(example.target)),
        })

    return rows
