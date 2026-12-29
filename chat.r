#!/bin/Rscript

source("common.r")
source("lm/lm.r")
source("lm/autoregression.r")
source("transformer/attention.r")
source("transformer/norm.r")
source("transformer/feedforward.r")
source("transformer/layer.r")
source("transformer/gradient.r")
source("transformer/transforme.r")
source("word2vec/tokenize.r")

readRDS("data/transformer.rds") -> model
readRDS("data/embeddings.rds") -> embeddings

rownames(embeddings) -> vocab
vocab_init(vocab) -> vocab

chat(model, vocab)
