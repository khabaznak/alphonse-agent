"""Start the frozen daemon through its package so relative imports resolve."""

from alphonse.agent_v2.daemon import main


if __name__ == "__main__":
    main()
