import simple_parsing

from context.args import Args
from context.methods import format_methods_table
from context.train import train


def main():
    args = simple_parsing.parse(Args)
    if args.list_methods:
        print(format_methods_table())
        return
    train(args)


if __name__ == "__main__":
    main()
