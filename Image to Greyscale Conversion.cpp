#include <sycl/sycl.hpp>
#include <vector>
#include <iostream>
#include <string>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "opencv2/imgcodecs.hpp"
#include <filesystem>


using namespace sycl;
using namespace cv;

void displayImage(Mat image) {
	
    imshow("Greyscale Preview", image);
    std::cout << "Image Displayed!\n" << "Press any key to close image preview! \n" << std::endl;
    int k = waitKey(0);
}

void resizeImage(Mat &image) {

	int new_width, new_height;
	std::cout << "Enter new width: " << "\n" << std::endl;
	std::cin >> new_width;
	if (new_width <= 0) {
		std::cerr << "Invalid resolution, displaying full-sized image" << std::endl;
		return;
	}
	std::cout << "Enter new height: " << "\n" << std::endl;
	std::cin >> new_height;
	if (new_height <= 0) {
		std::cerr << "Invalid resolution, displaying full-sized image" << std::endl;
		return;
	}
	resize(image, image, Size(new_width, new_height));
	std::cout << "Image resized to " << new_width << "x" << new_height << "\n" << std::endl;
	
}

int main(int argc, char* argv[]) {
	
	std::cout << "Image to Greyscale Conversion using SYCL and OpenCV by Dimitris" << "\n" << std::endl;

	std::cout << "Current OpenCV Version: " << CV_VERSION << "\n" << std::endl;
	
	// inform user of current path
	std::cout << "Image should be at path: " << std::filesystem::current_path()  << "\n" << std::endl;

	// look for user image
	std::cout << "Please input your image name (with extension): " << "\n" << std::endl;
	std::string image_name;
	std::cin >> image_name;
	std::cout << "Searching for " << image_name << "\n" << std::endl;

	// create source matrix
	Mat src = imread(image_name, IMREAD_COLOR);
	if (src.empty()) {
		std::cout << "Could not open or find the image." << "\n" << std::endl;
		return 2;
	}
	std::cout << "Successfully found " << image_name << "\n" << std::endl;

	// create greyscale matrix
	Mat dst(src.rows, src.cols, CV_8UC1); 

	// make matrices continuous if not already
	if (!src.isContinuous()) {
		src.clone();
	}
	if (!dst.isContinuous()) {
		dst.clone();
	}

	// ! SYCL code starts here !
	
	// initialize queue and select gpu as default for work

	try {
		queue q;
		if (device::get_devices(info::device_type::gpu).empty()) {
			queue q{ default_selector{} };
		}
		else {
			queue q{ gpu_selector{} };
		}

		// print current device used
		std::cout << "Running on " << q.get_device().get_info<info::device::name>() << "\n" << std::endl;

		// allocate USM shared memory 
		auto usm_in = malloc_shared<unsigned char>(src.total() * src.elemSize(), q);
		auto usm_out = malloc_shared<unsigned char>(dst.total(), q); // greyscale has 1 channel

		// copy data from src to USM memory
		std::memcpy(usm_in, src.data, src.total() * src.elemSize());

		// start counting
		auto start = std::chrono::steady_clock::now();

		// parallel for -> pixel by pixel conversion
		q.submit([&](handler& h) {
			h.parallel_for(range<1>(src.total()), [=](id<1> idx) {
				int i = idx[0];
				int blue = usm_in[i * 3 + 0];
				int green = usm_in[i * 3 + 1];
				int red = usm_in[i * 3 + 2];
				// convert to greyscale using luminosity method
				usm_out[i] = static_cast<uchar>(0.21 * red + 0.72 * green + 0.07 * blue);
				});
			}).wait();
		// end counting and calculate duration
		auto end = std::chrono::steady_clock::now();

		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

		// copy data from USM memory to dst
		std::memcpy(dst.data, usm_out, src.total());

		// save greyscale image
		cv::imwrite("greyscale_version.png", dst);

		// free USM memory
		free(usm_in, q);
		free(usm_out, q);

		std::cout << "Time taken for conversion: " << duration << " ms\n" << std::endl;

		std::cout << "Do you want to manually resize the image before displaying? (y/n): " << "\n" << std::endl;

		char resize_choice;
		std::cin >> resize_choice;
		
		if (resize_choice == 'y' || resize_choice == 'Y') {
			resizeImage(dst);
			displayImage(dst);
		}
		else if (resize_choice == 'n' || resize_choice == 'N') {
			displayImage(dst);
		}
		else {
			std::cerr << "Invalid choice, displaying default image size." << std::endl;
			displayImage(dst);
		}
		
	}

	catch (exception const& e) {
		std::cerr << "SYCL exception caught: " << e.what() << "\n" << std::endl;
		return 1;
	}
		
		
		return 0;
		}

