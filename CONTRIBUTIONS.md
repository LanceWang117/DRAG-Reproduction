# Contributions and Team Responsibilities

Group 4's work covers DRAG reproduction, implementation of internal and external improvements, controlled evaluation, and preparation of the final technical findings. Implementation ownership and supporting team responsibilities are distinguished below; proposal development does not imply that every proposed feature was selected for the final system.

## Songtao Wang — External Routing and Evaluation Lead

Songtao led the system integration and experimental validation work across the reproduction and improvement stages:

- Established and debugged the local and rented-GPU environments, including the model, retrieval corpus and prebuilt index.
- Organized the paired Naive RAG/DRAG reproduction and fixed question manifests.
- Proposed the external question-classification and routing approach to balance answer quality and processing time.
- Developed and integrated the JEV/local-LLM routing interfaces, prompt configurations, fixed policy and formal evaluation entry points, with AI-assisted implementation support.
- Designed and executed the internal candidate-screening workflow, classifier comparisons and complete-system evaluations; assessed quality and timing trade-offs and coordinated final feature selection.
- Integrated the retained internal requirements 06/07 with the external router, preserved experimental evidence, and verified the aggregate results against evaluated item records.
- Prepared the recorded GPU demonstration, consolidated final technical results for the presentation/report, and organized the final code and execution documentation.

## Kevin Osei Arthur — Internal Improvement Development Lead

Kevin developed the internal improvement proposals and their implementation framework:

- Analyzed the internal DRAG mechanism and developed the full set of internal requirement implementations, including both the retained and unselected experimental options.
- Implemented the `drag_plus` framework, feature controls and supporting offline tests for evidence handling, debate execution, scheduling and other internal proposals.
- Developed the repeated-query and no-new-passage checks retained as final internal requirements 06 and 07.
- Provided internal design and operational documentation supporting integration and evaluation.

Subsequent integration and evaluation-record changes are recorded in the project history and relevant source comments. Unselected internal implementations remain available for inspection but are not represented as enabled final improvements.

## Shared Analysis and Presentation Responsibilities

**Masuk Ur Rahman Shodoy, Suma Vaishnavi Chengalavala, and AR RAFI IBENKARIM** share the supporting role allocation: improvement analysis, dataset organization and background review, interpretation of experimental results, and preparation/review of presentation and report material.

These supporting responsibilities are recorded collectively. Individual software implementation is attributed separately above and in the repository history.

## Upstream Work and Tools

The original DRAG algorithm and unchanged source snapshot belong to the upstream authors and retain their license and attribution. The team's improvements build on that work and on FlashRAG interfaces. AI-assisted tools supported implementation, testing, analysis and documentation; measured findings come from saved experimental executions.
