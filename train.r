#!/bin/Rscript

source("common.r")
source("word2vec/tokenize.r")
source("transformer/attention.r")
source("transformer/norm.r")
source("transformer/feedforward.r")
source("transformer/layer.r")
source("transformer/sgd.r")
source("transformer/adam.r")
source("transformer/gradient.r")
source("transformer/transforme.r")
source("lm/autoregression.r")
source("lm/train.r")

commandArgs(trailingOnly = TRUE) -> args
if(length(args) == 0)
    stop("No input provided.\nUsage: train.r <corpus> <model.rds to continue training?>")

scan(args[1], what="", sep="\n") -> corpus_raw
unique(corpus_raw) -> vocab

model <- transformer_init(
	vocab = length(vocab),
	dim = 64,
	n_layers = 4,
	n_heads = 4,
	tokens = 64
)

vocab_init(vocab) -> vocab
unname(vocab $ word2id [corpus_raw] ) -> corpus

if(length(args) > 1)
	readRDS(args[2]) -> model

train(model, corpus, epochs = 100, lr = 2e-4, context = 64)
