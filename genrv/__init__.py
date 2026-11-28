"""생성형 리얼리티 뷰(G1~G7) 학습 코드.

공개 주행 데이터와 자체 주행 녹화를 공통 클립 형식(tar 샤드)으로 바꾸고(genrv.prepare),
그 샤드로 오토인코더(genrv.train_ae)부터 학습한다. 계획은 docs/10_mini_reality_view_build_plan.md,
데이터와 실행 명령은 docs/11_genrv_data_and_training.md 에 있다.
"""
