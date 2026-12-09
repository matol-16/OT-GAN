import os
import argparse
#from train import train_and_evaluate
from . import train
from . import utils

#defining a custom argument type: list of strings:
def list_of_strings(arg):
    return arg.split(',')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparams")
    parser.add_argument(
        '-a',
        "--plot",
        action = "store_true",
        help="Train or just plot")
    
    parser.add_argument("--verbose", action="store_true",
                    help="increase output verbosity")

    parser.add_argument(
        '-c',
        "--channels",
        type=int,
        default=3,
        metavar="N",
        help="Nb of channels 1 for MNIST  ; 3 for CIFAR , 3 by default",
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        default=64,
        metavar="N",
        help="Batch size for training and scoring(default: 64)",
    )
    parser.add_argument(
        '-se',
        "--save_epoch",
        type=int,
        default=2,
        metavar="N",
        help="Saving model every N epoch",
    )
    parser.add_argument(
        '-si',
        "--sample_interval",
        type=int,
        default=1,
        metavar="N",
        help="Interval number for sampling image from generator and saving them ",
    )
    parser.add_argument("--score", dest="score", action="store_true")
    parser.add_argument("--no-score", dest="score", action="store_false")
    parser.add_argument('-gs', "--backp_sinkhorn", action = "store_true", help="backpropagate through the sinhorn algo as in Genevay" )
    parser.add_argument('-gv', "--genevay", action = "store_true", help="genevay loss")
    parser.add_argument('-e', "--epsilon", type=float, default=0.1, help="regularization parameter" )
    
    
    parser.add_argument('-p', "--path", type=list_of_strings, default=[""], help="output_path list" )
    
    parser.add_argument('-na', "--exp_names", type=list_of_strings, default=[""], help="output_path list" )

    
    parser.add_argument('-sk', "--sinkiter", type=int, default=100, help="sinkhorn_iterations" )

    parser.set_defaults(score=True)
    args = parser.parse_args()
    print("args.train")
    print(args)
    #save args
    

    
    
    if args.plot:
        print("paths:")
        print(args.path)
        paths = ["./"+path+"results" for path in args.path]
        utils.plot_inception_scores(paths=paths, batch_size=args.batch_size, exp_names=args.exp_names)
        
    else:
        if not len(args.path)==1:
            raise ValueError("only one path when training")
        path=args.path[0]
        
        
        if not os.path.exists("./"+path):
            os.makedirs("./"+path)
            
        args_dict = vars(args)
            
        import json
        
        with open("./"+path+'args.json', "w") as f:
            json.dump(args_dict, f)
        train.train_and_evaluate(
                    channels=args.channels, 
                    batch_size=args.batch_size, 
                    INCEPTION_SCORE=args.score,
                    save_epoch=args.save_epoch,
                    sample_interval=args.sample_interval,
                    epsilon = args.epsilon,
                    backp_sinkhorn=args.backp_sinkhorn,
                    genevay= args.genevay,
                    maxiter=args.sinkiter,
                    run_dir=path
                )
