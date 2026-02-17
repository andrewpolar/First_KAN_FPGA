#pragma once
#include <memory>
#include <vector>
#include <cfloat>
#include <random>
#include <ctime>

//KAN integer. Prediction of determinants of random 2 * 2 matrices.
//Coding: Andrew Polar
//This is all integers version FPGA friendly, no division, and even no if/else operations in 
//the core logic.

//Data generation
std::vector<std::vector<int>> GenerateInput(std::mt19937& rng, int nRecords, int nFeatures, int min, int max) {
	std::uniform_int_distribution<int> dist(min, max);
	std::vector<std::vector<int>> x(nRecords);
	for (int i = 0; i < nRecords; ++i) {
		x[i] = std::vector<int>(nFeatures);
		for (int j = 0; j < nFeatures; ++j) {
			x[i][j] = dist(rng);
		}
	}
	return x;
}
int Determinant(const std::vector<std::vector<int>>& matrix) {
	size_t n = (int)matrix.size();
	if (n == 1) {
		return matrix[0][0];
	}
	if (n == 2) {
		return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
	}
	int det = 0;
	for (size_t col = 0; col < n; ++col) {
		std::vector<std::vector<int>> subMatrix(n - 1, std::vector<int>(n - 1));
		for (size_t i = 1; i < n; ++i) {
			int subCol = 0;
			for (size_t j = 0; j < n; ++j) {
				if (j == col) continue;
				subMatrix[i - 1][subCol++] = matrix[i][j];
			}
		}
		det += (col % 2 == 0 ? 1 : -1) * matrix[0][col] * Determinant(subMatrix);
	}
	return det;
}
int ComputeDeterminant(const std::vector<int>& input, int N) {
	std::vector<std::vector<int>> matrix(N, std::vector<int>(N, 0));
	int cnt = 0;
	for (int i = 0; i < N; ++i) {
		for (int j = 0; j < N; ++j) {
			matrix[i][j] = input[cnt++];
		}
	}
	return Determinant(matrix);
}
std::vector<int> ComputeDeterminantTarget(const std::vector<std::vector<int>>& x, int nMatrixSize) {
	size_t nRecords = (int)x.size();
	std::vector<int> target(nRecords);
	size_t counter = 0;
	while (true) {
		target[counter] = ComputeDeterminant(x[counter], nMatrixSize);
		if (++counter >= nRecords) break;
	}
	return target;
}
//end data generation

//KAN's core
struct Function {
	std::vector<short> f;
	short offset;
	short index;
};

void InitializeFunction(Function& F, short nPoints, short fmin, short fmax, std::mt19937& rng) {
	short range = (fmax - fmin) >> 2;
	short mean = (fmax + fmin) >> 1;
	F.f.resize(nPoints);
	std::uniform_int_distribution<short> dist(mean - range, mean + range);
	for (int j = 0; j < nPoints; ++j) {
		F.f[j] = dist(rng);
	}
}

short Compute(short diff, short delta_shift, Function& F) {
	short D = diff;
	F.index = D >> delta_shift;
	F.offset = D & ((1 << delta_shift) - 1);
	int Q = F.f[F.index + 1] - F.f[F.index];
	Q *= F.offset;
	Q >>= delta_shift;
	Q += F.f[F.index];
	return (short)Q;
}

short GetInnerResidual(short outer_residual, short outer_shift, Function& F) {
	int product = (F.f[F.index + 1] - F.f[F.index]) * outer_residual;
	return (short)(product >> outer_shift);
}

short GetDelta_F1(short residual, short segment_shift, short learning_shift, Function& F) {
	return ((residual >> learning_shift) * F.offset) >> segment_shift;
}

short GetDelta_F2(short residual, short learning_shift, short deltaF1) {
	return (residual >> learning_shift) - deltaF1;
}

void Update_F1(short deltaF1, Function& F) {
	F.f[F.index + 1] += deltaF1;
}

void Update_F2(short deltaF2, Function& F) {
	F.f[F.index] += deltaF2;
}

short ReduceVector(const std::vector<short>& V, short mult, short denom, short min, short max) {
	int x = 0;
	for (short i = 0; i < (short)V.size(); ++i) {
		x += V[i];
	}
	x *= mult;
	x >>= denom;
	if (x <= min) x = min + 1;
	if (x >= max) x = max - 1;
	return (short)x;
}

void ShowKAN(short FeatureMin, short FeatureMax, short InnerShift, short InnerPoints,
	const std::vector<std::unique_ptr<Function>>& inner, 
	short TargetMin, short TargetMax, short OuterShift, short OuterPoints,
	const std::vector<std::unique_ptr<Function>>& outer) {

	printf("Inner layer limits [%d, %d], segment size %d\n", FeatureMin, FeatureMax, (1 << InnerShift));
	printf("-------------------------------------------\n");
	int cnt = 0;
	for (int i = 0; i < (int)inner.size(); ++i) {
		for (int j = 0; j < inner[i]->f.size(); ++j) {
			printf("%5d, ", inner[i]->f[j]);
		}
		printf("\n");
		if (++cnt >= InnerPoints) {
			printf("\n");
			cnt = 0;
		}
	}
	printf("\n");


	printf("Outer layer limits [%d, %d], segment size %d\n", TargetMin, TargetMax, (1 << OuterShift));
	printf("-------------------------------------------\n");
	cnt = 0;
	for (int i = 0; i < (int)outer.size(); ++i) {
		for (int j = 0; j < outer[i]->f.size(); ++j) {
			printf("%5d, ", outer[i]->f[j]);
		}
		printf("\n");
	}
	printf("\n");
}

void ShowMatrix(const std::vector<std::vector<int>>& M) {
	for (int i = 0; i < (int)M.size(); ++i) {
		for (int j = 0; j < (int)M[i].size(); ++j) {
			printf("16'sd%d, ", M[i][j]);
		}
		printf("\n");
	}
}

void ShowVector(const std::vector<int>& V) {
	int cnt = 0; 
	for (int i = 0; i < (int)V.size(); ++i) {
		if (V[i] < 0) printf("-16'sd%d, ", -V[i]);
		else printf("16'sd%d, ", V[i]);
		if (++cnt >= 8) {
			printf("\n");
			cnt = 0;
		}
	}
}

void ShowInnerOuter(const std::vector<std::unique_ptr<Function>>& inner_outer) {
	int cnt = 0;
	for (int i = 0; i < (int)inner_outer.size(); ++i) {
		for (int j = 0; j < inner_outer[i]->f.size(); ++j) {
			if (inner_outer[i]->f[j] < 0) printf("-16'sd%d, ", -inner_outer[i]->f[j]);
			else printf("16'sd%d, ", inner_outer[i]->f[j]);
		}
		printf("\n");
	}
}

int main() {
	//std::mt19937 rng(std::random_device{}());
	std::mt19937 rng(1);
	//data
	const short TrainingRecords = (1 << 12);
	const short ValidationRecords = (1 << 10);
	const short MatrixSize = 2;
	const short Features = MatrixSize * MatrixSize;

	const short InnerShift = 4;
	const short InnerPoints = 4;
	const short FeatureMax = (1 << InnerShift) * (InnerPoints - 1);
	const short FeatureMin = 0;

	auto features_training = GenerateInput(rng, TrainingRecords, Features, FeatureMin + 1, FeatureMax - 1);
	auto features_validation = GenerateInput(rng, ValidationRecords, Features, FeatureMin + 1, FeatureMax -1);
	auto targets_training = ComputeDeterminantTarget(features_training, MatrixSize);
	auto targets_validation = ComputeDeterminantTarget(features_validation, MatrixSize);

	clock_t start_application = clock();
	clock_t current_time = clock();

	auto result = std::minmax_element(targets_training.begin(), targets_training.end());
	short min = *result.first;
	short max = *result.second;
	short range = max - min;
	const short OuterShift = 7;
	short OuterPoints = range / (1 << OuterShift);
	if (0 == OuterPoints % 2) OuterPoints += 1;
	const short TargetMax = (OuterPoints / 2) * (1 << OuterShift);
	const short TargetMin = -TargetMax;

	//network
	const short InnerBlocks = 9;
	const short InnerLearningShift = 8;
	const short OuterLearningShift = 4;

	const short MultInner = 1;
	const short DenomInner = 2;
	const short MultOuter = 227;
	const short DenomOuter = 11;
	const short nEpochs = 2;

	//auxiliary buffers
	std::vector<std::vector<short>> intermediate_matrix(InnerBlocks, std::vector<short>(Features, 0));
	std::vector<short> intermediate_vector(InnerBlocks);
	std::vector<short> outer_vector(InnerBlocks);
	std::vector<short> inner_residual(InnerBlocks);
	std::vector<short> delta_F1(InnerBlocks);
	std::vector<short> delta_F2(InnerBlocks);
	std::vector<std::vector<short>> delta_F1_matrix(InnerBlocks, std::vector<short>(Features, 0));
	std::vector<std::vector<short>> delta_F2_matrix(InnerBlocks, std::vector<short>(Features, 0));
	short predicted;
	short outer_residual;

	//functions
	std::vector<std::unique_ptr<Function>> innerFunctions;
	for (int i = 0; i < InnerBlocks * Features; ++i) {
		auto function = std::make_unique<Function>();
		InitializeFunction(*function, InnerPoints, TargetMin, TargetMax, rng);
		innerFunctions.push_back(std::move(function));
	}
	std::vector<std::unique_ptr<Function>> outerFunctions;
	for (int i = 0; i < InnerBlocks; ++i) {
		auto function = std::make_unique<Function>();
		InitializeFunction(*function, OuterPoints, TargetMin, TargetMax, rng);
		outerFunctions.push_back(std::move(function));
	}

	//training
	printf("Targets are determinants of random 2 * 2 matrices, %d training records\n", TrainingRecords);
	printf("Epochs ");
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		for (int record = 0; record < TrainingRecords; ++record) {
			//1 FPGA cycle
			for (int k = 0; k < InnerBlocks; ++k) {
				for (int j = 0; j < Features; ++j) {
					intermediate_matrix[k][j] = Compute(features_training[record][j] - FeatureMin, InnerShift, *innerFunctions[k * Features + j]);
				}
			}
			//1 FPGA cycle
			for (int k = 0; k < InnerBlocks; ++k) {
				intermediate_vector[k] = ReduceVector(intermediate_matrix[k], MultInner, DenomInner, TargetMin, TargetMax);
			}

			//1 FPGA cycle
			for (int j = 0; j < InnerBlocks; ++j) {
				outer_vector[j] = Compute(intermediate_vector[j] - TargetMin, OuterShift, *outerFunctions[j]);
			}

			//1 FPGA cycle
			predicted = ReduceVector(outer_vector, MultOuter, DenomOuter, TargetMin, TargetMax);

			//1 FPGA cycle
			outer_residual = targets_training[record] - predicted;

			//here forward pass is completed and backprop started

			//1 FPGA cycle
			for (int j = 0; j < InnerBlocks; ++j) {
				inner_residual[j] = GetInnerResidual(outer_residual, OuterShift, *outerFunctions[j]);
			}

			//1 FPGA cycle
			for (int j = 0; j < InnerBlocks; ++j) {
				delta_F1[j] = GetDelta_F1(outer_residual, OuterShift, OuterLearningShift, *outerFunctions[j]);
			}

			//1 FPGA cycle
			for (int j = 0; j < InnerBlocks; ++j) {
				delta_F2[j] = GetDelta_F2(outer_residual, OuterLearningShift, delta_F1[j]);
			}

			//1 FPGA cycle
			for (int k = 0; k < InnerBlocks; ++k) {
				for (int j = 0; j < Features; ++j) {
					delta_F1_matrix[k][j] = GetDelta_F1(inner_residual[k], InnerShift, InnerLearningShift, *innerFunctions[k * Features + j]);
				}
			}

			//1 FPGA cycle
			for (int k = 0; k < InnerBlocks; ++k) {
				for (int j = 0; j < Features; ++j) {
					delta_F2_matrix[k][j] = GetDelta_F2(inner_residual[k], InnerLearningShift, delta_F1_matrix[k][j]);
				}
			}

			//here backprop is comleted and update started

			//1 FPGA cycle
			for (int j = 0; j < InnerBlocks; ++j) {
				Update_F1(delta_F1[j], *outerFunctions[j]);
			}

			//1 FPGA cycle
			for (int j = 0; j < InnerBlocks; ++j) {
				Update_F2(delta_F2[j], *outerFunctions[j]);
			}

			//1 FPGA cycle
			for (int k = 0; k < InnerBlocks; ++k) {
				for (int j = 0; j < Features; ++j) {
					Update_F1(delta_F1_matrix[k][j], *innerFunctions[k * Features + j]);
				}
			}

			//1 FPGA cycle
			for (int k = 0; k < InnerBlocks; ++k) {
				for (int j = 0; j < Features; ++j) {
					Update_F2(delta_F2_matrix[k][j], *innerFunctions[k * Features + j]);
				}
			}
		}
		printf("%d ", epoch + 1);
	}
	printf("\n");

	//validation
	int error = 0;
	short tmin = targets_validation[0];
	short tmax = targets_validation[0];
	for (int record = 0; record < ValidationRecords; ++record) {
		for (int k = 0; k < InnerBlocks; ++k) {
			for (int j = 0; j < Features; ++j) {
				intermediate_matrix[k][j] = Compute(features_validation[record][j] - FeatureMin, InnerShift, *innerFunctions[k * Features + j]);
			}
		}
		for (int k = 0; k < InnerBlocks; ++k) {
			intermediate_vector[k] = ReduceVector(intermediate_matrix[k], MultInner, DenomInner, TargetMin, TargetMax);
		}

		for (int j = 0; j < InnerBlocks; ++j) {
			outer_vector[j] = Compute(intermediate_vector[j] - TargetMin, OuterShift, *outerFunctions[j]);
		}

		predicted = ReduceVector(outer_vector, MultOuter, DenomOuter, TargetMin, TargetMax);

		if (targets_validation[record] > predicted) error += targets_validation[record] - predicted;
		else error += predicted - targets_validation[record];

		if (targets_validation[record] < tmin) tmin = targets_validation[record];
		if (targets_validation[record] > tmax) tmax = targets_validation[record];
	}

	current_time = clock();
	printf("Mean error %d for %d unseen records, ranges for validation set [%d, %d], time %2.3f sec.\n", error >> 10,
		ValidationRecords, tmin, tmax, (double)(current_time - start_application) / CLOCKS_PER_SEC);
	printf("\n");

	//ShowKAN(FeatureMin, FeatureMax, InnerShift, InnerPoints, innerFunctions,
	//	TargetMin, TargetMax, OuterShift, OuterPoints, outerFunctions);
}

