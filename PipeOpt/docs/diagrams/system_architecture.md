```mermaid
flowchart TD
    A["User Configuration"]
    A --> B["PipeOpt Framework"]
    B --> C["Pipeline Scheduling Simulator"]
    B --> D["Memory Analysis"]
    B --> E["GPU Benchmarking"]
    C --> F["GPipe Scheduler"]
    C --> G["Simplified 1F1B Scheduler"]
    F --> H["Schedule Validation"]
    G --> H
    H --> I["Performance Metrics"]
    D --> J["Activation Memory Analysis"]
    J --> K["Memory Estimator"]
    I --> L["Microbatch Optimizer"]
    K --> L
    L --> M["Selected Microbatch Configuration"]
    E --> N["Real Single-GPU Experiments"]
    N --> O["Throughput and GPU Memory Measurements"]
    M --> P["Results and Visualization"]
    O --> P
    I --> P
    K --> P
    P --> Q["Graphs, CSV Files and Reports"]
```