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

commandArgs(trailingOnly = TRUE) -> args
if(length(args) == 0)
    stop("No input provided.\nUsage: chat.r <model.rds> <corpus>")
if(length(args) == 1)
	stop("Corpus not provided")

readRDS(args[1]) -> model

unique(scan(args[2], what="", sep="\n")) -> vocab
vocab_init(vocab) -> vocab

chat(model, vocab)
