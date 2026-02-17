//This is first in the history of mankind successful training of Kolmogorov-Arnold network 
//on FPGA board. In the best traditions for debut it is toy example. It only trains 
//to predict determinants of 2 * 2 matrices. Training and validation sets are provided 
//by files. It needs 14 cycles per record. Provided the device operating frequency, 
//it can process over 7 million records for the second. The number of cycles depends 
//only on the number of layers, not on the size of the model. Any two layer KAN will 
//need same 14 cycles per record. More advanced devices, available on the market, 
//can be even 8 times faster. 
//RTL code by Andrew Polar. The concept of Mike Poluektov and Andrew Polar. 
//expected value 76 for validation set, it is shown in LEDs, ranges for validation values [-2062, 2044].
//The relative error is about 2%, but accuracy can be increased by using longer 
//integers. The details can be found on OpenKAN.org. 

module Det22 #(
    parameter shortint N_FEATURES   = 4,
    parameter shortint N_T_RECORDS  = 4096,
    parameter shortint N_V_RECORDS  = 1024,
    //
    parameter shortint N_FEATURE_MIN = 0,
    parameter shortint N_FEATURE_MAX = 48,
    parameter shortint N_TARGET_MIN = -2048,
    parameter shortint N_TARGET_MAX = 2048,
    //
    parameter shortint N_INNER_SHIFT = 4,
    parameter shortint N_OUTER_SHIFT = 7,
    parameter shortint N_INNER_POINTS = 4,
    parameter shortint N_OUTER_POINTS = 33,
    //
    parameter shortint N_INNER_BLOCKS = 9,
    //
    parameter shortint N_INNER_LEARNING_SHIFT = 8,
    parameter shortint N_OUTER_LEARNING_SHIFT = 4,
    //
    parameter shortint N_MULT_INNER = 1,
    parameter shortint N_MULT_OUTER = 227,
    parameter shortint N_DENOM_INNER = 2,
    parameter shortint N_DENOM_OUTER = 11,
    //
    parameter shortint N_EPOCHS = 2
    )(
    input  logic        CLK100MHZ,
    input  logic        CPU_RESETN,
    output logic [15:0] LED    
    );
    
    //data
    logic signed [15:0] flat_features_training   [0:N_T_RECORDS*N_FEATURES-1];
    logic signed [15:0] flat_features_validation [0:N_V_RECORDS*N_FEATURES-1];
    logic signed [15:0] targets_training         [0:N_T_RECORDS - 1];
    logic signed [15:0] targets_validation       [0:N_V_RECORDS - 1];
    
    //initial model
    logic signed [15:0] flat_inner [0:N_FEATURES*N_INNER_BLOCKS*N_INNER_POINTS-1];
    logic signed [15:0] flat_outer [0:N_INNER_BLOCKS*N_OUTER_POINTS-1];
    
//    logic signed [15:0] features_training[0:N_T_RECORDS-1][0:N_FEATURES-1];
//    logic signed [15:0] features_validation[0:N_V_RECORDS-1][0:N_FEATURES-1];
    
    //function structures
    typedef struct {
        logic signed [15:0] f [0:35];  //it is simply max possible size
        logic signed [15:0] offset;
        logic [5:0] index;      
    } Function_t;          
    Function_t F_INNER [0:N_FEATURES*N_INNER_BLOCKS-1];
    Function_t F_OUTER [0:N_INNER_BLOCKS-1];
    
    //auxiliary buffers
    logic signed [15:0] intermediate_matrix[0:N_INNER_BLOCKS-1][0:N_FEATURES-1];
    logic signed [15:0] intermediate_vector[0:N_INNER_BLOCKS-1];
    logic signed [15:0] outer_vector[0:N_INNER_BLOCKS-1];
    logic signed [15:0] inner_residual[0:N_INNER_BLOCKS-1]; 
    logic signed [15:0] predicted;
    logic signed [15:0] outer_residual;
    logic signed [31:0] error;
    logic signed [15:0] updates_vector[0:N_INNER_BLOCKS-1];
    logic signed [15:0] updates_matrix[0:N_INNER_BLOCKS-1][0:N_FEATURES-1];   
    logic signed [15:0] delta_F1[0:N_INNER_BLOCKS];    
	logic signed [15:0] delta_F2[0:N_INNER_BLOCKS];
	logic signed [15:0] delta_F1_matrix[0:N_INNER_BLOCKS-1][0:N_FEATURES-1];
	logic signed [15:0] delta_F2_matrix[0:N_INNER_BLOCKS-1][0:N_FEATURES-1];
    
    initial begin
        //load data
        targets_validation       = '{`include "targets_validation.svh"};
        targets_training         = '{`include "targets_training.svh"};
        flat_features_training   = '{`include "features_training.svh"};
        flat_features_validation = '{`include "features_validation.svh"};
        
        //load raw initial model data
        flat_inner = '{`include "inner.svh"};
        flat_outer = '{`include "outer.svh"};
          
        //the code down to end of initial is for simulation only          
        //making structures
//        for (int i = 0, k = 0; i < N_FEATURES * N_INNER_BLOCKS; i++, k += N_INNER_POINTS)
//            for (int j = 0; j < N_INNER_POINTS; j++) 
//                F_INNER[i].f[j] = flat_inner[k + j];                       
        
//        for (int i = 0, k = 0; i < N_INNER_BLOCKS; i++, k += N_OUTER_POINTS) 
//            for (int j = 0; j < N_OUTER_POINTS; j++) 
//                F_OUTER[i].f[j] = flat_outer[k + j];                       
 
//        //training
//        for (int epoch = 0; epoch < N_EPOCHS; ++epoch) begin
//            for (int record = 0; record < N_T_RECORDS; ++record) begin
            
//                //1 FPGA cycle
//			     for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//				    for (int j = 0; j < N_FEATURES; ++j) begin
//					   intermediate_matrix[k][j] = Compute(flat_features_training[record*N_FEATURES + j] - N_FEATURE_MIN, N_INNER_SHIFT, F_INNER[k * N_FEATURES + j]);
//				    end
//			     end
			     
//			     //1 FPGA cycle
//			     for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//				    intermediate_vector[k] = ReduceVectorFeatures(intermediate_matrix[k], N_MULT_INNER, N_DENOM_INNER, N_TARGET_MIN, N_TARGET_MAX);
//			     end
			     
//			     //1 FPGA cycle
//			     for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//				    outer_vector[j] = Compute(intermediate_vector[j] - N_TARGET_MIN, N_OUTER_SHIFT, F_OUTER[j]);
//			     end
			     
//			     //1 FPGA cycle
//			     predicted = ReduceVectorInnerBlocks(outer_vector, N_MULT_OUTER, N_DENOM_OUTER, N_TARGET_MIN, N_TARGET_MAX);
			     
//			     //1 FPGA cycle
//			     outer_residual = targets_training[record] - predicted;
			     
//			     //forward pass ended, next is backprop		     
			     
//			     //1 FPGA cycle
//			     for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//				     inner_residual[j] = (32'($signed(GetDifference(F_OUTER[j]))) * $signed(outer_residual)) >>> N_OUTER_SHIFT;
//			     end
			     
//			     //1 FPGA cycle
//			     for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//				    delta_F1[j] = GetDelta_F1(outer_residual, N_OUTER_SHIFT, N_OUTER_LEARNING_SHIFT, F_OUTER[j]);
//			     end

//			     //1 FPGA cycle
//			     for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//				    delta_F2[j] = GetDelta_F2(outer_residual, N_OUTER_LEARNING_SHIFT, delta_F1[j]);
//			     end

//			     //1 FPGA cycle
//			     for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//				    for (int j = 0; j < N_FEATURES; ++j) begin
//					   delta_F1_matrix[k][j] = GetDelta_F1(inner_residual[k], N_INNER_SHIFT, N_INNER_LEARNING_SHIFT, F_INNER[k * N_FEATURES + j]);
//				    end
//			     end

//			     //1 FPGA cycle
//			     for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//				    for (int j = 0; j < N_FEATURES; ++j) begin
//					   delta_F2_matrix[k][j] = GetDelta_F2(inner_residual[k], N_INNER_LEARNING_SHIFT, delta_F1_matrix[k][j]);
//				    end
//			     end
			
//			     //backprop is completed, next is update
			     
//			     //1 FPGA cycle
//			     for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//				    Update_F1(delta_F1[j], F_OUTER[j]);
//			     end

//			     //1 FPGA cycle
//			     for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//				    Update_F2(delta_F2[j], F_OUTER[j]);
//			     end

//			     //1 FPGA cycle
//			     for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//				    for (int j = 0; j < N_FEATURES; ++j) begin
//					   Update_F1(delta_F1_matrix[k][j], F_INNER[k * N_FEATURES + j]);
//				    end
//			     end

//			     //1 FPGA cycle
//			     for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//				    for (int j = 0; j < N_FEATURES; ++j) begin
//					   Update_F2(delta_F2_matrix[k][j], F_INNER[k * N_FEATURES + j]);
//				    end
//			     end
			     	      
//            end //record
//        end //epoch, end training
        
//        //validation
//        error = 0;
//        for (int record = 0; record < N_V_RECORDS; ++record) begin
        
//            for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//		       for (int j = 0; j < N_FEATURES; ++j) begin
//			     intermediate_matrix[k][j] = Compute(flat_features_validation[record*N_FEATURES + j] - N_FEATURE_MIN, N_INNER_SHIFT, F_INNER[k * N_FEATURES + j]);
//			   end
//			end
			     
//		    for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
//		      intermediate_vector[k] = ReduceVectorFeatures(intermediate_matrix[k], N_MULT_INNER, N_DENOM_INNER, N_TARGET_MIN, N_TARGET_MAX);
//			end
			     
//			for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
//		      outer_vector[j] = Compute(intermediate_vector[j] - N_TARGET_MIN, N_OUTER_SHIFT, F_OUTER[j]);
//			end
			     
//		    predicted = ReduceVectorInnerBlocks(outer_vector, N_MULT_OUTER, N_DENOM_OUTER, N_TARGET_MIN, N_TARGET_MAX);
		    
//		    if (targets_validation[record] > predicted) error += targets_validation[record] - predicted;
//            else error += predicted - targets_validation[record];
//        end //validation
        
//        $display("average error on validation set %0d", error >>> 10);
        
    end //initial begin
    
    function automatic logic signed [15:0] Compute(input logic signed [15:0] diff, input logic signed [15:0] delta_shift, ref Function_t F);
        logic signed [15:0] D;
        logic signed [31:0] Q;
        begin
            D = diff;           
            F.index = D >>> delta_shift;
            F.offset = D & ((16'd1 << delta_shift) - 1);
	        Q = F.f[F.index + 1] - F.f[F.index];
	        Q *= F.offset;
	        Q = Q >>> delta_shift;
	        Q += F.f[F.index];
            return Q[15:0];
        end
    endfunction

    function automatic signed [15:0] ReduceVectorFeatures(input signed [15:0] V [N_FEATURES], input signed [15:0] mult,
        input [5:0]  denom, input signed [15:0] min, input signed [15:0] max);

        logic signed [31:0] x;
        int i;
        x = 0;
        for (i = 0; i < N_FEATURES; i++) begin
            x += V[i];
        end

        x = x * mult;
        x = x >>> denom;

        if (x <= min) x = min + 1;
        else if (x >= max) x = max - 1;
        return x[15:0];
    endfunction
    
    function automatic signed [15:0] ReduceVectorInnerBlocks(input signed [15:0] V [N_INNER_BLOCKS], input signed [15:0] mult,
        input [5:0]  denom, input signed [15:0] min, input signed [15:0] max);

        logic signed [31:0] x;
        int i;
        x = 0;
        for (i = 0; i < N_INNER_BLOCKS; i++) begin
            x += V[i];
        end

        x = x * mult;
        x = x >>> denom;

        if (x <= min) x = min + 1;
        else if (x >= max) x = max - 1;
        return x[15:0];
    endfunction  
    
    function automatic signed [15:0] GetDifference(ref Function_t F);
	   return F.f[F.index + 1] - F.f[F.index];
    endfunction
      
    function automatic signed [15:0] GetDelta_F1(input logic signed [15:0] residual, input logic signed [15:0] segment_shift, 
       input logic signed [15:0] learning_shift, ref Function_t F);
	   return ((residual >>> learning_shift) * F.offset) >>> segment_shift;
	endfunction;

    function automatic signed [15:0] GetDelta_F2(input signed [15:0] residual, input signed [15:0] learning_shift, 
       input signed [15:0] deltaF1); 
	   return (residual >>> learning_shift) - deltaF1;
    endfunction

    task automatic Update_F1(input signed [15:0] deltaF1, ref Function_t F); 
	   F.f[F.index + 1] += deltaF1;
    endtask

    task automatic Update_F2(input signed [15:0] deltaF2, ref Function_t F);
	   F.f[F.index] += deltaF2;
    endtask
      
    typedef enum logic [8:0] {
        S_INIT, S_INNER_COMPUTE, S_INNER_REDUCE, 
        S_OUTER_COMPUTE, S_OUTER_REDUCE, S_OUTER_RESIDUAL,
        S_INNER_RESIDUAL, 
        S_DELTA_F1, S_DELTA_F2, S_DELTA_F1_MATRIX, S_DELTA_F2_MATRIX,
        UPDATE_F1, UPDATE_F2, UPDATE_F1_MATRIX, UPDATE_F2_MATRIX,
        S_NAVIGATE,
        S_VALIDATION_INNER_COMPUTE, S_VALIDATION_INNER_REDUCE, 
        S_VALIDATION_OUTER_COMPUTE, S_VALIDATION_OUTER_REDUCE,
        S_VALIDATION_NAVIGATE,
        S_DONE
    } state_t;
    state_t state;
    
    int epoch;
    int record;
    logic signed [15:0] diff;
       
    always_ff @(posedge CLK100MHZ or negedge CPU_RESETN) begin
        if (!CPU_RESETN) begin
            epoch      <= 0;
            record     <= 0;
            error      <= 0;
            state      <= S_INIT;
        end
        else begin
 
        case(state)

            S_INIT: begin
                state <= S_INNER_COMPUTE;
                
                for (int i = 0, k = 0; i < N_FEATURES * N_INNER_BLOCKS; i++, k += N_INNER_POINTS)
                    for (int j = 0; j < N_INNER_POINTS; j++) 
                        F_INNER[i].f[j] <= flat_inner[k + j];                       
        
                for (int i = 0, k = 0; i < N_INNER_BLOCKS; i++, k += N_OUTER_POINTS) 
                    for (int j = 0; j < N_OUTER_POINTS; j++) 
                        F_OUTER[i].f[j] <= flat_outer[k + j];                         
            end
            
            S_INNER_COMPUTE: begin
                state <= S_INNER_REDUCE;
               
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
				    for (int j = 0; j < N_FEATURES; ++j) begin
					   intermediate_matrix[k][j] = Compute(flat_features_training[record*N_FEATURES + j] - N_FEATURE_MIN, N_INNER_SHIFT, F_INNER[k * N_FEATURES + j]);
				    end
			     end			     
            end
          
            S_INNER_REDUCE: begin
                state <= S_OUTER_COMPUTE;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
				    intermediate_vector[k] <= ReduceVectorFeatures(intermediate_matrix[k], N_MULT_INNER, N_DENOM_INNER, N_TARGET_MIN, N_TARGET_MAX);
			    end
            end
            
            S_OUTER_COMPUTE: begin
                state <= S_OUTER_REDUCE;
                
                for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
				    outer_vector[j] <= Compute(intermediate_vector[j] - N_TARGET_MIN, N_OUTER_SHIFT, F_OUTER[j]);
			     end
            end
            
            S_OUTER_REDUCE: begin
                state <= S_OUTER_RESIDUAL;
                
                predicted <= ReduceVectorInnerBlocks(outer_vector, N_MULT_OUTER, N_DENOM_OUTER, N_TARGET_MIN, N_TARGET_MAX);
            end
            
            S_OUTER_RESIDUAL: begin
                state <= S_INNER_RESIDUAL;
                
                outer_residual <= targets_training[record] - predicted;
            end
            
            S_INNER_RESIDUAL: begin
                state <= S_DELTA_F1;
                
                for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
				     inner_residual[j] <= (32'($signed(GetDifference(F_OUTER[j]))) * $signed(outer_residual)) >>> N_OUTER_SHIFT;
			     end
            end
            
            S_DELTA_F1: begin
                state <= S_DELTA_F2;
                
                 for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
				    delta_F1[j] <= GetDelta_F1(outer_residual, N_OUTER_SHIFT, N_OUTER_LEARNING_SHIFT, F_OUTER[j]);
			     end
            end
            
            S_DELTA_F2: begin
                state <= S_DELTA_F1_MATRIX;
                
                for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
				    delta_F2[j] <= GetDelta_F2(outer_residual, N_OUTER_LEARNING_SHIFT, delta_F1[j]);
			     end             
            end
            
            S_DELTA_F1_MATRIX: begin
                state <= S_DELTA_F2_MATRIX;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
				    for (int j = 0; j < N_FEATURES; ++j) begin
					   delta_F1_matrix[k][j] <= GetDelta_F1(inner_residual[k], N_INNER_SHIFT, N_INNER_LEARNING_SHIFT, F_INNER[k * N_FEATURES + j]);
				    end
			    end                
            end
            
            S_DELTA_F2_MATRIX: begin
                state <= UPDATE_F1;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
				    for (int j = 0; j < N_FEATURES; ++j) begin
					   delta_F2_matrix[k][j] <= GetDelta_F2(inner_residual[k], N_INNER_LEARNING_SHIFT, delta_F1_matrix[k][j]);
				    end
			     end
            end 
            
            UPDATE_F1: begin
                state <= UPDATE_F2;
                
                for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
				    Update_F1(delta_F1[j], F_OUTER[j]);
			    end
            end
            
            UPDATE_F2: begin
                state <= UPDATE_F1_MATRIX;
                
                for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
				    Update_F2(delta_F2[j], F_OUTER[j]);
		        end
            end
            
            UPDATE_F1_MATRIX: begin
                state <= UPDATE_F2_MATRIX;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
				    for (int j = 0; j < N_FEATURES; ++j) begin
					   Update_F1(delta_F1_matrix[k][j], F_INNER[k * N_FEATURES + j]);
				    end
			     end
            end
            
            UPDATE_F2_MATRIX: begin
                state <= S_NAVIGATE;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
				    for (int j = 0; j < N_FEATURES; ++j) begin
					   Update_F2(delta_F2_matrix[k][j], F_INNER[k * N_FEATURES + j]);
				    end
			    end
           end 
            
            S_NAVIGATE: begin
                
               if (record < N_T_RECORDS - 1) begin
                    record <= record + 1;
                    state  <= S_INNER_COMPUTE; 
               end else begin
                    record <= 0;
                    if (epoch < N_EPOCHS - 1) begin 
                        epoch <= epoch + 1;
                        state <= S_INNER_COMPUTE;
                    end else begin
                        record <= 0;
                        error <= 0;
                        state <= S_VALIDATION_INNER_COMPUTE;
                    end
                end
            end
            
            S_VALIDATION_INNER_COMPUTE: begin
                state <= S_VALIDATION_INNER_REDUCE;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
		          for (int j = 0; j < N_FEATURES; ++j) begin
			         intermediate_matrix[k][j] = Compute(flat_features_validation[record*N_FEATURES + j] - N_FEATURE_MIN, N_INNER_SHIFT, F_INNER[k * N_FEATURES + j]);
			     end
			   end
            end
            
            S_VALIDATION_INNER_REDUCE: begin
                state <= S_VALIDATION_OUTER_COMPUTE;
                
                for (int k = 0; k < N_INNER_BLOCKS; ++k) begin
		          intermediate_vector[k] <= ReduceVectorFeatures(intermediate_matrix[k], N_MULT_INNER, N_DENOM_INNER, N_TARGET_MIN, N_TARGET_MAX);
			    end
            end
            
            S_VALIDATION_OUTER_COMPUTE: begin
                state <= S_VALIDATION_OUTER_REDUCE;
                
                for (int j = 0; j < N_INNER_BLOCKS; ++j) begin
		          outer_vector[j] <= Compute(intermediate_vector[j] - N_TARGET_MIN, N_OUTER_SHIFT, F_OUTER[j]);
			    end
            end
            
            S_VALIDATION_OUTER_REDUCE: begin
                state <= S_VALIDATION_NAVIGATE;  
                            
                predicted <= ReduceVectorInnerBlocks(outer_vector, N_MULT_OUTER, N_DENOM_OUTER, N_TARGET_MIN, N_TARGET_MAX);
            end
            
            S_VALIDATION_NAVIGATE: begin
                diff = (targets_validation[record] > predicted) ?  (targets_validation[record] - predicted) : (predicted - targets_validation[record]);
                error <= error + diff;
 
                if (record < N_V_RECORDS - 1) begin
                    record <= record + 1;
                    state  <= S_VALIDATION_INNER_COMPUTE; 
               end else begin
                    state <= S_DONE;
               end
            end
            
            S_DONE: begin
            end

       endcase
       end 
    end //always
    
    assign LED = (error >>> 10) & 16'hFFFF;
endmodule
