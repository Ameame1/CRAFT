"""Compare matched v2 runs using the common Base/GRPO plotting code."""

if __package__:
    from .compare_base_grpo import main
else:
    from compare_base_grpo import main


if __name__ == "__main__":
    main(default_version="v2")
