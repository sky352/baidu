from setuptools import setup, find_packages

setup(
    name="marketing-agent-swarm",
    version="1.0.0",
    description="基于 Skills-Agent 两层架构的营销数据分析多智能体协作系统",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "openai>=1.33.0,<2.0.0",
        "pymilvus>=2.3.0",
        "sentence-transformers>=5.0.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "loguru>=0.7.0",
        "pyyaml>=6.0.0",
        "scikit-learn>=1.3.0",
    ],
    extras_require={
        "modeling": ["xgboost>=2.0.0"],
        "memory": ["mem0ai>=0.1.0", "redis>=5.2.0"],
        "search": ["duckduckgo-search>=6.3.5", "beautifulsoup4>=4.12.3"],
    },
    entry_points={
        "console_scripts": [
            "marketing-agent=main:main",
        ],
    },
)
