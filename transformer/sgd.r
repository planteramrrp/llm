sgd_step <- function(gradients, model, lr = 0.05){

        # apply gradients

        model $ embeddings <- model $ embeddings - gradients $ embeddings * lr
        model $ Wpos       <- model $ Wpos       - gradients $ Wpos * lr
        model $ gamma      <- model $ gamma      - gradients $ gamma * lr

        for( i in seq_along(model $ layers) ){
                gradient <- gradients $ layers [[i]]

                model $ layers [[i]] $ gamma1 <- model $ layers [[i]] $ gamma1 - gradient $ gamma1 * lr
                model $ layers [[i]] $ gamma2 <- model $ layers [[i]] $ gamma2 - gradient $ gamma2 * lr
                model $ layers [[i]] $ ffn $ W1 <- model $ layers [[i]] $ ffn $ W1 - gradient $ W1 * lr
                model $ layers [[i]] $ ffn $ W2 <- model $ layers [[i]] $ ffn $ W2 - gradient $ W2 * lr
                model $ layers [[i]] $ ffn $ b1 <- model $ layers [[i]] $ ffn $ b1 - gradient $ b1 * lr
                model $ layers [[i]] $ ffn $ b2 <- model $ layers [[i]] $ ffn $ b2 - gradient $ b2 * lr
                model $ layers [[i]] $ WO <- model $ layers [[i]] $ WO - gradient $ WO * lr

                for( h in seq_along(model $ layers [[i]] $ heads) ){
                        head_gradient <- gradient $ heads [[h]]

                        model $ layers [[i]] $ heads [[h]] $ WQ <- model $ layers [[i]] $ heads [[h]] $ WQ - lr * head_gradient $ dWQ
                        model $ layers [[i]] $ heads [[h]] $ WK <- model $ layers [[i]] $ heads [[h]] $ WK - lr * head_gradient $ dWK
                        model $ layers [[i]] $ heads [[h]] $ WV <- model $ layers [[i]] $ heads [[h]] $ WV - lr * head_gradient $ dWV
                }
        }

        model
}

