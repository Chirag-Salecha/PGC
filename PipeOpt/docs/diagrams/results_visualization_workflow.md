

flowchart TD

&#x20;   A\["Collect Experiment Results"] --> B\["Pipeline Simulation Results"]

&#x20;   A --> C\["Single-GPU Benchmark Results"]



&#x20;   B --> D\["Analyze Makespan"]

&#x20;   B --> E\["Analyze GPU Utilization and Idle Time"]

&#x20;   B --> F\["Analyze Modeled Activation Memory"]



&#x20;   C --> G\["Analyze Throughput"]

&#x20;   C --> H\["Analyze Execution Time"]

&#x20;   C --> I\["Analyze Peak Allocated GPU Memory"]



&#x20;   D --> J\["Organize Results"]

&#x20;   E --> J

&#x20;   F --> J

&#x20;   G --> J

&#x20;   H --> J

&#x20;   I --> J



&#x20;   J --> K\["Save Results in CSV and Text Files"]

&#x20;   K --> L\["Generate Performance Graphs"]

&#x20;   L --> M\["Compare Scheduling Strategies"]

&#x20;   L --> N\["Compare Microbatch Configurations"]

&#x20;   M --> O\["Interpret Experimental Results"]

&#x20;   N --> O

&#x20;   O --> P\["Document Findings and Limitations"]



