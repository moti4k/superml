"""Registered recipes. All learned transformations are fitted in the training fold."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


@dataclass(frozen=True)
class Recipe:
    name: str
    model: str
    encoding: str
    engineering: str
    hypothesis: str
    control: str | None
    evidence: tuple[str, ...]


BANK = (
    Recipe("linear_onehot", "linear", "onehot", "none",
           "An additive sparse model is a competitive low-variance control.", None, ("sparse-linear",)),
    Recipe("extra_trees_ordinal", "extra_trees", "ordinal", "none",
           "Tree interactions add signal beyond additive effects.", "linear_onehot", ("tabular-trees",)),
    Recipe("hist_ordinal", "hist", "ordinal", "none",
           "Boosted partitions add interactions and handle missing values.", "extra_trees_ordinal", ("tabular-trees",)),
    Recipe("hist_frequency", "hist", "frequency", "none",
           "Frequency adds a stable rarity feature alongside category identity.", "hist_ordinal", ("category-encoding",)),
    Recipe("linear_rare", "linear", "rare", "none",
           "Pooling very rare categories lowers variance for an additive model.", "linear_onehot", ("category-encoding",)),
    Recipe("hist_calendar", "hist", "ordinal", "calendar",
           "Calendar phase and working-day interactions add causal history proxies.", "hist_ordinal", ("calendar",)),
    Recipe("linear_calendar", "linear", "onehot", "calendar",
           "Calendar features provide nonlinear basis functions for an additive model.", "linear_onehot", ("calendar",)),
    Recipe("hist_titanic", "hist", "ordinal", "titanic",
           "Row-local titles and household size add signal at prediction time.", "hist_ordinal", ("domain-features",)),
    Recipe("linear_titanic", "linear", "onehot", "titanic",
           "Row-local titles and household size help a sparse model generalize to new tickets.", "linear_onehot", ("domain-features",)),
    Recipe("hist_spaceship", "hist", "ordinal", "spaceship",
           "Cabin structure and total observed spend add signal within a passenger row.", "hist_ordinal",
           ("domain-features",)),
    Recipe("linear_spaceship", "linear", "onehot", "spaceship",
           "Cabin structure and missing-aware spend summaries help a sparse model.", "linear_onehot",
           ("domain-features",)),
    Recipe("text_word", "linear", "word", "none",
           "Word and phrase frequencies give a lexical baseline.", None, ("text-representation",)),
    Recipe("text_word_only", "linear", "unigram", "none",
           "Removing sparse bigrams improves estimation on small corpora.", "text_word", ("text-representation",)),
    Recipe("text_char", "linear", "char", "none",
           "Character n-grams retain spelling variants and punctuation.", "text_word", ("text-representation",)),
    Recipe("text_stem", "linear", "stem", "none",
           "Stemming merges morphological variants and changes lexical sparsity.", "text_word", ("text-representation",)),
    Recipe("text_word_char", "linear", "word_char", "none",
           "Character and word representations provide complementary signal.", "text_word", ("text-representation", "ensemble")),
)


PAIRED_BANK = (
    Recipe("linear_hour_profile", "linear", "onehot", "hour_profile",
           "A separate hourly profile per working-day status captures sharp peaks.",
           "linear_onehot", ("calendar",)),
    Recipe("text_char_word_downweighted", "linear", "char_word_light", "none",
           "A smaller word feature block can add lexical signal while preserving the character pathway.",
           "text_char", ("text-representation",)),
    Recipe("text_char_stable", "linear", "char_stable", "none",
           "A deterministic tie order preserves the capped character vocabulary across refits.",
           "text_char", ("text-representation",)),
    Recipe("linear_rare_log_count", "linear", "rare_log_count", "none",
           "A fold-local log count adds rarity information to pooled category indicators.",
           "linear_onehot", ("category-encoding",)),
)

INDEPENDENT_FORESTS = Recipe(
    "extra_trees_independent", "extra_trees_independent", "ordinal", "none",
    "Separate tree partitions allow each target to use different features and thresholds.",
    None, ("multi-target-partitions",),
)

TEXT_ENCODINGS = {"word", "unigram", "char", "char_stable", "stem", "word_char", "char_word_light"}


class RowFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, kind, calendar=(), titanic=False, spaceship=False):
        self.kind = kind
        self.calendar = calendar
        self.titanic = titanic
        self.spaceship = spaceship

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        out = x.copy()
        if self.kind == "titanic":
            out["person_title"] = x["Name"].str.extract(r",\s*([^.]*)\.", expand=False)
            out["household_size"] = x["SibSp"] + x["Parch"] + 1
            out["fare_per_person"] = x["Fare"] / out["household_size"]
        if self.titanic:
            out = out.drop(columns="Name")
        if self.kind == "spaceship":
            cabin = x["Cabin"].str.extract(r"([^/]+)/(\d+)/([^/]+)")
            out["cabin_deck"], out["cabin_side"] = cabin[0], cabin[2]
            out["cabin_number"] = pd.to_numeric(cabin[1], errors="coerce")
            expenses = x[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]]
            out["observed_spend"] = expenses.sum(axis=1, min_count=1)
            out["known_spend_count"] = expenses.notna().sum(axis=1)
        if self.spaceship:
            out = out.drop(columns="Cabin")
        if self.kind == "calendar":
            periods = {"hour": 24, "weekday": 7, "month": 12}
            for col in self.calendar:
                if col not in periods:
                    continue
                angle = 2 * np.pi * pd.to_numeric(x[col]) / periods[col]
                out[f"{col}_sin"] = np.sin(angle)
                out[f"{col}_cos"] = np.cos(angle)
            if {"hour", "workingday"} <= set(self.calendar):
                hour = pd.to_numeric(x["hour"])
                out["work_morning"] = pd.to_numeric(x["workingday"]) * hour.between(7, 9)
                out["work_evening"] = pd.to_numeric(x["workingday"]) * hour.between(16, 19)
        if self.kind == "hour_profile":
            hour = x["hour"].astype("Int64")
            workday = x["workingday"].astype("Int64")
            out["hour_by_workingday"] = (hour + 24 * workday).map(
                lambda value: str(value) if pd.notna(value) else np.nan
            )
        return out


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        self.frequencies_ = {col: x[col].value_counts(normalize=True) for col in x.columns}
        return self

    def transform(self, x):
        return np.column_stack([x[col].map(freq).fillna(0.0) for col, freq in self.frequencies_.items()])


class LogCountEncoder(FrequencyEncoder):
    def fit(self, x, y=None):
        self.frequencies_ = {col: np.log1p(x[col].value_counts()) for col in x.columns}
        return self


def stem_tokens(text):
    from nltk.stem.snowball import EnglishStemmer
    return _stem_tokens(text, EnglishStemmer())


def _stem_tokens(text, stemmer):
    import re
    return [stemmer.stem(token) for token in re.findall(r"(?u)\b\w\w+\b", text)]


class StableCharCounts(CountVectorizer):
    """Keep the most frequent terms, breaking frequency ties by term name."""

    def __init__(self, feature_limit=40000):
        super().__init__(analyzer="char", ngram_range=(3, 5), min_df=2)
        self.feature_limit = feature_limit

    def fit_transform(self, raw_documents, y=None):
        if type(self.feature_limit) is not int or self.feature_limit < 1:
            raise ValueError("The character vocabulary limit must be a positive integer")
        counts = super().fit_transform(raw_documents, y)
        if counts.shape[1] <= self.feature_limit:
            return counts
        terms = self.get_feature_names_out()
        totals = np.asarray(counts.sum(axis=0)).ravel()
        keep = np.sort(np.lexsort((terms, -totals))[:self.feature_limit])
        self.vocabulary_ = {term: index for index, term in enumerate(terms[keep])}
        return counts[:, keep].tocsr()


def vectorizer(encoding):
    if encoding == "char_stable":
        return make_pipeline(StableCharCounts(), TfidfTransformer())
    if encoding == "char":
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=40000)
    settings = {"ngram_range": (1, 1) if encoding == "unigram" else (1, 2), "min_df": 2}
    if encoding == "stem":
        settings.update(tokenizer=stem_tokens, token_pattern=None)
    return TfidfVectorizer(**settings)


def numeric_columns(x):
    return list(x.select_dtypes(include=np.number).columns)


def categorical_columns(x):
    return list(x.select_dtypes(exclude=np.number).columns)


def base_model_features(x, task):
    return RowFeatures("none", titanic=task.titanic, spaceship=task.spaceship).transform(x)


def build(task, recipe, seed):
    if task.text:
        encodings = ("word", "char") if recipe.encoding in {"word_char", "char_word_light"} else (recipe.encoding,)
        weights = {"word": .5} if recipe.encoding == "char_word_light" else None
        return make_pipeline(
            ColumnTransformer([(encoding, vectorizer(encoding), task.text) for encoding in encodings],
                              sparse_threshold=1.0, transformer_weights=weights),
            LogisticRegression(C=3, max_iter=500, random_state=seed),
        )

    engineering = RowFeatures(recipe.engineering, tuple(task.calendar), task.titanic, task.spaceship)
    encoding = recipe.encoding
    is_sparse = encoding in {"onehot", "rare", "rare_log_count"}
    if is_sparse:
        categoricals = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", min_frequency=5 if encoding in {"rare", "rare_log_count"} else None),
        )
        numerics = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                 StandardScaler())
    else:
        categoricals = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                      encoded_missing_value=-2)
        numerics = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    branches = [("num", numerics, numeric_columns), ("cat", categoricals, categorical_columns)]
    if encoding == "frequency":
        branches.append(("frequency", FrequencyEncoder(), categorical_columns))
    if encoding == "rare_log_count":
        branches.append(("count", make_pipeline(LogCountEncoder(), StandardScaler()),
                         categorical_columns))
    processors = ColumnTransformer(branches, sparse_threshold=1.0 if is_sparse else 0.0)

    if recipe.model == "hist":
        kind = HistGradientBoostingClassifier if task.classification else HistGradientBoostingRegressor
        estimator = kind(max_iter=150, learning_rate=.07, max_leaf_nodes=31,
                         early_stopping=False, random_state=seed)
    elif recipe.model in {"extra_trees", "extra_trees_independent"}:
        kind = ExtraTreesClassifier if task.classification else ExtraTreesRegressor
        estimator = kind(n_estimators=100, min_samples_leaf=2, max_features=.8, random_state=seed, n_jobs=1)
    else:
        estimator = (LogisticRegression(C=1, max_iter=1000, random_state=seed)
                     if task.classification else Ridge(alpha=10, solver="lsqr"))
    if task.multi_target and recipe.model in {"hist", "extra_trees_independent"}:
        estimator = MultiOutputRegressor(estimator, n_jobs=1)
    model = make_pipeline(engineering, processors, estimator)
    if task.metric == "rmsle":
        return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    if task.metric == "log_rmse":
        return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp, check_inverse=False)
    return model


def compatible(task, x, *, include_paired=False):
    base = base_model_features(x, task)
    categories = categorical_columns(base)
    recipes = []
    for recipe in (*BANK, *PAIRED_BANK) if include_paired else BANK:
        if (recipe.encoding in TEXT_ENCODINGS) != bool(task.text):
            continue
        if recipe.engineering == "calendar" and not task.calendar:
            continue
        if recipe.engineering == "titanic" and not task.titanic:
            continue
        if recipe.engineering == "spaceship" and not task.spaceship:
            continue
        if recipe.encoding in {"frequency", "rare", "rare_log_count"} and not categories:
            continue
        if recipe.engineering == "hour_profile" and not {"hour", "workingday"} <= set(task.calendar) & set(base):
            continue
        recipes.append(recipe)
    if task.multi_target:
        forest = next(recipe for recipe in recipes if recipe.name == "extra_trees_ordinal")
        recipes.remove(forest)
        return [INDEPENDENT_FORESTS, forest, *recipes]
    return recipes
