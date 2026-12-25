#include "wiApplication.h"
#include "wiRenderPath.h"
#include "wiRenderer.h"
#include "wiHelper.h"
#include "wiTimer.h"
#include "wiInput.h"
#include "wiBacklog.h"
#include "wiApplication_BindLua.h"
#include "wiVersion.h"
#include "wiEnums.h"
#include "wiTextureHelper.h"
#include "wiProfiler.h"
#include "wiInitializer.h"
#include "wiArguments.h"
#include "wiFont.h"
#include "wiImage.h"
#include "wiEventHandler.h"
#include "wiPlatform.h"

#ifdef PLATFORM_PS5
#include "wiGraphicsDevice_PS5.h"
#else
#include "wiGraphicsDevice_DX12.h"
#include "wiGraphicsDevice_Vulkan.h"
#endif // PLATFORM_PS5

#include <string>
#include <algorithm>
#include <new>
#include <cstdlib>
#include <atomic>
#include <thread>  // GGMAX 3.141: exit watchdog after the device-lost dialog
#include <chrono>

//#define WICKED_ENGINE_HEAP_ALLOCATION_COUNTER

#ifdef WICKED_ENGINE_HEAP_ALLOCATION_COUNTER
static std::atomic<uint32_t> number_of_heap_allocations{ 0 };
static std::atomic<size_t> size_of_heap_allocations{ 0 };
#endif // WICKED_ENGINE_HEAP_ALLOCATION_COUNTER

using namespace wi::graphics;

#ifdef PLATFORM_WINDOWS_DESKTOP
// GGMAX 3.141: set by the DX12 device-removal report (wiGraphicsDevice_DX12.cpp).
namespace wi::graphics
{
	extern std::atomic<bool> gg_removal_report_ready;
	extern std::atomic<uint64_t> gg_removal_at_ms;
	extern void (*gg_removal_game_context_hook)();
	bool gg_RemovalShouldOfferDred();
	bool gg_CreateDredFlagFile();
}
namespace wi::backlog { void FreezeLogfile(); } // GGMAX 3.141 (wiBacklog.cpp)
namespace wi { bool gg_vsync_always_rebuild = false; } // GGMAX BR-0037: harness A/B, true = rebuild on every VSync event
#endif // PLATFORM_WINDOWS_DESKTOP

namespace wi
{
	// GGMAX 1.32c: wall time of SubmitCommandLists (queue submits + Present + swapchain pacing),
	// measured OUTSIDE the profiler's CPU-frame span. Read by the game's perf harness.
	float gg_app_submit_present_ms = 0.0f;

	void Application::Initialize()
	{
		if (initialized)
		{
			return;
		}
		initialized = true;

		wi::initializer::InitializeComponentsAsync();

		alwaysactive = wi::arguments::HasArgument("alwaysactive");

		// Note: lua is always initialized immediately on main thread by wi::initializer, so this is safe to do:
		assert(wi::initializer::IsInitializeFinished(wi::initializer::INITIALIZED_SYSTEM_LUA));
		Luna<wi::lua::Application_BindLua>::push_global(wi::lua::GetLuaState(), "main", this);
		Luna<wi::lua::Application_BindLua>::push_global(wi::lua::GetLuaState(), "application", this);
	}

	void Application::ActivatePath(RenderPath* component, float fadeSeconds, wi::Color fadeColor, FadeManager::FadeType fadetype)
	{
		if (component != nullptr)
		{
			component->init(canvas);
		}

		// Fade manager will activate on fadeout
		fadeManager.Start(fadeSeconds, fadeColor, [this, component]() {

			if (activePath != nullptr)
			{
				activePath->Stop();
			}

			if (component != nullptr)
			{
				component->Start();
			}
			activePath = component;
		}, fadetype);

		fadeManager.Update(0); // If user calls ActivatePath without fadeout, it will be instant
	}

	void Application::Run()
	{
		// ★★ GGMAX 3.26 - the ONE place a device loss is reported to the user, and the only
		// thread it is safe to report it from.
		//
		// Previously two threads raced to raise modal boxes about the same removal: this loop (from
		// inside SubmitCommandLists, mid-frame) and the async removal handler (on a threadpool
		// thread, with a NULL owner window). Both now only log. Here, at the top of a frame with
		// nothing recorded and nothing in flight, a modal box is harmless - and we stop rendering
		// rather than driving a dead device round the loop again.
		if (graphicsDevice != nullptr && graphicsDevice->IsDeviceRemoved())
		{
			// ⚠ GGMAX 3.35g: NO dynamic_cast here. This used to be
			//     auto* gg_dx12 = dynamic_cast<GraphicsDevice_DX12*>(graphicsDevice.get());
			// and on 2026-08-29 __RTDynamicCast threw out of it, so a device loss that this block
			// exists to report POLITELY became an unhandled C++ exception and a silent close - the
			// user got nothing, not even the message naming the log files. ClaimDeviceRemovedReport
			// is virtual on the base now, so this is plain dispatch through a pointer we have
			// already successfully called a virtual on one line above.
#ifdef PLATFORM_WINDOWS_DESKTOP
			// GGMAX 3.141: let the removal report finish first - it often runs on a threadpool thread,
			// writes the files the dialog points at, and the game appends its own context once it is
			// done (gg_removal_game_context_hook, just before the box). Capped at 5 s so a reporter that
			// dies part-way still leaves the user a dialog.
			if (!wi::graphics::gg_removal_report_ready.load(std::memory_order_acquire) &&
				GetTickCount64() - wi::graphics::gg_removal_at_ms.load(std::memory_order_relaxed) < 5000)
			{
				return;
			}
#endif // PLATFORM_WINDOWS_DESKTOP
			if (graphicsDevice->ClaimDeviceRemovedReport())
			{
				// GGMAX 3.141: the message now carries the cause code, the GPU and driver, and what the
				// tester should do (wiGraphicsDevice_DX12.cpp gg_RemovalAdvice); 3.35i's fixed tail
				// ("see log.txt and dred_report.txt") is step 2 of that.
#ifdef PLATFORM_WINDOWS_DESKTOP
				// The game adds what only it knows (mode, level, settings) - here, on the MAIN thread,
				// after the engine report and before the box, so it cannot race either.
				if (wi::graphics::gg_removal_game_context_hook != nullptr)
				{
					wi::graphics::gg_removal_game_context_hook();
				}
				// Tracing was off: let the tester turn it on with one click instead of making a file.
				if (wi::graphics::gg_RemovalShouldOfferDred())
				{
					if (wi::helper::messageBoxCustom(graphicsDevice->GetDeviceRemovedMessage()
						+ "\nTurn on detailed GPU tracing (DRED) for the next launches?", "Graphics device lost", "YesNo")
						== wi::helper::MessageBoxResult::Yes)
					{
						if (!wi::graphics::gg_CreateDredFlagFile())
						{
							wi::helper::messageBox("dred.txt could not be created next to GameGuruMAX.exe - the folder may not be writable. "
								"You can create an empty file with that name yourself.", "Graphics device lost");
						}
					}
				}
				else
#endif // PLATFORM_WINDOWS_DESKTOP
				wi::helper::messageBox(graphicsDevice->GetDeviceRemovedMessage(), "Graphics device lost");
#ifdef PLATFORM_WINDOWS_DESKTOP
				// GGMAX 3.141: log.txt now holds the engine report, the DRED trace, the game block and the
				// dialog's outcome. Freeze it, so the failures of whatever still runs into the dead device
				// cannot push the report out of its 500 entries.
				wi::backlog::FreezeLogfile();
#endif // PLATFORM_WINDOWS_DESKTOP
				wi::platform::Exit();
#ifdef PLATFORM_WINDOWS_DESKTOP
				// GGMAX 3.141: Exit() only posts WM_QUIT, and a message pump nested inside a level load can eat it
				// (EmptyMessages drops it on purpose, the DBP core pump and titleslua's blocking loop lose it;
				// StartForceRender now re-posts it), and the app would then keep running into a dead device after
				// OK (from reading the code; not reproduced). The report is on disk and the user has been told the
				// app must close, so if the normal exit has not happened 10 s from now, end the process.
				std::thread([] {
					std::this_thread::sleep_for(std::chrono::seconds(10));
					TerminateProcess(GetCurrentProcess(), 1);
				}).detach();
#endif // PLATFORM_WINDOWS_DESKTOP
			}
			return;
		}

		// A5: a resize that arrived while a frame was recording is applied here, where it is safe.
		if (gg_resize_pending)
		{
			gg_resize_pending = false;
			SetWindow(window);
		}

		if (!initialized)
		{
			// Initialize in a lazy way, so the user application doesn't have to call this explicitly
			Initialize();
			initialized = true;
		}

		// A5: from here to the end of SubmitCommandLists we are recording. Anything that would
		// destroy the swapchain in this window must defer.
		// ★★★ SAVE AND RESTORE, not set-and-clear. Run() genuinely nests in this codebase:
		// StartForceRender pumps the message queue and then calls RunCustom(), which re-enters this
		// function, from five call sites. A guard that clears to false on inner exit would strip the
		// flag off the OUTER frame and leave its second half unguarded - exactly the window the
		// guard exists to close.
		struct GGFrameScope
		{
			bool& f;
			const bool prev;
			GGFrameScope(bool& b) : f(b), prev(b) { f = true; }
			~GGFrameScope() { f = prev; }
		} gg_frame_scope(gg_in_frame);

		wi::font::UpdateAtlas(canvas.GetDPIScaling());

		ColorSpace colorspace = graphicsDevice->GetSwapChainColorSpace(&swapChain);
		if (colorspace == ColorSpace::HDR10_ST2084)
		{
			// In HDR10, we perform the compositing in a custom linear color space render target
			//	The reason is that blending doesn't look good in HDR10 color space
			//	In HDR10 the composition is done like:
			//	rendertargetPreHDR10:
			//		- RenderPath3D: linear space
			//		- RenderPath2D: SRGB space -> linear space with HDR scaling
			//	swapChain:
			//		- HDR10 composition: linear -> HDR10_ST2084
			if (!rendertargetPreHDR10.IsValid())
			{
				TextureDesc desc;
				desc.width = swapChain.desc.width;
				desc.height = swapChain.desc.height;
				desc.format = Format::R11G11B10_FLOAT;
				desc.bind_flags = BindFlag::RENDER_TARGET | BindFlag::SHADER_RESOURCE;
				// try to set background color for swapchain color as if it's using hdr scaling:
				desc.clear.color[0] = swapChain.desc.clear_color[0] * 9;
				desc.clear.color[1] = swapChain.desc.clear_color[1] * 9;
				desc.clear.color[2] = swapChain.desc.clear_color[2] * 9;
				desc.clear.color[3] = swapChain.desc.clear_color[3];
				bool success = graphicsDevice->CreateTexture(&desc, nullptr, &rendertargetPreHDR10);
				assert(success);
				graphicsDevice->SetName(&rendertargetPreHDR10, "Application::rendertargetPreHDR10");
			}
		}
		else
		{
			// If swapchain is SRGB or Linear HDR, it can be used for blending and rendertargetPreHDR10 is not needed
			//	- If it is SRGB, the render path will ensure tonemapping to SDR
			//	- If it is Linear HDR, we can blend trivially in linear space
			rendertargetPreHDR10 = {};
		}

		if (!wi::initializer::IsInitializeFinished())
		{
			// Until engine is not loaded, present initialization screen...
			CommandList cmd = graphicsDevice->BeginCommandList();
			if (rendertargetPreHDR10.IsValid())
			{
				graphicsDevice->RenderPassBegin(&rendertargetPreHDR10, cmd, true);
			}
			else
			{
				graphicsDevice->RenderPassBegin(&swapChain, cmd);
			}
			Viewport viewport;
			viewport.width = (float)swapChain.desc.width;
			viewport.height = (float)swapChain.desc.height;
			graphicsDevice->BindViewports(1, &viewport, cmd);
			static bool splash_screen_check = false;
			if (!splash_screen.IsValid() && !splash_screen_check)
			{
				splash_screen_check = true;
				std::string splash_screen_path = wi::helper::GetCurrentPath() + "/splash_screen.png";
				if (wi::helper::FileExists(splash_screen_path))
				{
					wi::Resource resource = wi::resourcemanager::Load(splash_screen_path);
					if (resource.IsValid())
					{
						splash_screen = resource.GetTexture();
						splash_screen_subresource = graphicsDevice->CreateSubresource(&splash_screen, SubresourceType::SRV, 0, 1, 0, 1); // only first mip! mipgen is not initialized at this point...
					}
				}
			}
			if (splash_screen.IsValid())
			{
				if (wi::initializer::IsInitializeFinished(wi::initializer::INITIALIZED_SYSTEM_IMAGE))
				{
					// Draw the splash screen while engine is initializing and image renderer is ready
					wi::image::SetCanvas(canvas);
					wi::image::Params fx;
					const TextureDesc& desc = splash_screen.GetDesc();
					const float canvas_aspect = canvas.GetLogicalWidth() / canvas.GetLogicalHeight();
					const float image_aspect = float(desc.width) / float(desc.height);
					if (canvas_aspect > image_aspect)
					{
						// display aspect is wider than image:
						fx.siz.x = canvas.GetLogicalWidth();
						fx.siz.y = canvas.GetLogicalHeight() / image_aspect * canvas_aspect;
					}
					else
					{
						// image aspect is wider or equal to display
						fx.siz.x = canvas.GetLogicalWidth() / canvas_aspect * image_aspect;
						fx.siz.y = canvas.GetLogicalHeight();
					}
					fx.pos = XMFLOAT3(canvas.GetLogicalWidth() * 0.5f, canvas.GetLogicalHeight() * 0.5f, 0);
					fx.pivot = XMFLOAT2(0.5f, 0.5f);
					if (colorspace != ColorSpace::SRGB)
					{
						fx.enableLinearOutputMapping(9);
					}
					fx.image_subresource = splash_screen_subresource;
					wi::image::Draw(&splash_screen, fx, cmd);
				}
			}
			else if (wi::initializer::IsInitializeFinished(wi::initializer::INITIALIZED_SYSTEM_FONT))
			{
				// If there is no splash screen, the log is rendered while engine is initializing
				ColorSpace colorspace = graphicsDevice->GetSwapChainColorSpace(&swapChain);
				wi::backlog::DrawOutputText(canvas, cmd, colorspace);
			}
			graphicsDevice->RenderPassEnd(cmd);

			if (rendertargetPreHDR10.IsValid() && wi::initializer::IsInitializeFinished(wi::initializer::INITIALIZED_SYSTEM_IMAGE))
			{
				// In HDR10, we perform a final mapping from linear to HDR10, into the swapchain
				graphicsDevice->RenderPassBegin(&swapChain, cmd);
				wi::image::Params fx;
				fx.enableFullScreen();
				fx.enableHDR10OutputMapping(); // this is doing the linear -> HDR10_ST2084 conversion
				wi::image::Draw(&rendertargetPreHDR10, fx, cmd);
				graphicsDevice->RenderPassEnd(cmd);
			}

			graphicsDevice->SubmitCommandLists();
			return;
		}

		splash_screen = {}; // splash screen no longer needed after initialization, it is deleted

		static bool startup_script = false;
		if (!startup_script)
		{
			startup_script = true;
			const std::string workingdir = wi::helper::GetCurrentPath() + "/";
			const std::string rewriteable_script_filename = workingdir + rewriteable_startup_script_text;
			if (wi::helper::FileExists(rewriteable_script_filename))
			{
				if (wi::lua::RunFile(rewriteable_script_filename))
				{
					wi::backlog::post("Executed startup file: " + rewriteable_script_filename);
				}
			}
			else
			{
				const std::string startup_lua_filename = workingdir + "startup.lua";
				if (wi::helper::FileExists(startup_lua_filename))
				{
					if (wi::lua::RunFile(startup_lua_filename))
					{
						wi::backlog::post("Executed startup file: " + startup_lua_filename);
					}
				}
				const std::string startup_luab_filename = workingdir + "startup.luab";
				if (wi::helper::FileExists(startup_luab_filename))
				{
					if (wi::lua::RunBinaryFile(startup_luab_filename))
					{
						wi::backlog::post("Executed startup file: " + startup_luab_filename);
					}
				}
			}
		}

		if (!is_window_active && !alwaysactive)
		{
			// If the application is not active, disable Update loops:
			deltaTimeAccumulator = 0;
			wi::helper::Sleep(10);
			wi::input::Update(window, canvas); // update input while inactive, this solves a problem with past inputs processed immediately after activation
			timer.record_elapsed_seconds(); // after application becomes active, delta time shouldn't spike, could blow up gameplay or physics
			return;
		}

		wi::profiler::BeginFrame();

		deltaTime = float(timer.record_elapsed_seconds());

		const float target_deltaTime = 1.0f / targetFrameRate;
		if (framerate_lock && deltaTime < target_deltaTime)
		{
			wi::helper::QuickSleep((target_deltaTime - deltaTime) * 1000);
			deltaTime += float(timer.record_elapsed_seconds());
		}

		// avoid instability caused by large delta time
		deltaTime = clamp(deltaTime, 0.0f, 0.5f);

		// GGMAX diag (Horseshoe warm-up stall hunt): bracket the untracked main-thread
		// stops between profiler BeginFrame and the Update/Render ranges.
		{
			auto gg_r = wi::profiler::BeginRangeCPU("App-Input");
			wi::input::Update(window, canvas);
			wi::profiler::EndRange(gg_r);
		}
		wi::profiler::gg_trace_mark("input");

		// Wake up the events that need to be executed on the main thread, in thread safe manner:
		{
			auto gg_r = wi::profiler::BeginRangeCPU("App-ThreadSafeEvents");
			wi::eventhandler::FireEvent(wi::eventhandler::EVENT_THREAD_SAFE_POINT, 0);
			wi::profiler::EndRange(gg_r);
		}
		wi::profiler::gg_trace_mark("threadsafe-events");

		fadeManager.Update(deltaTime);

		if (activePath != nullptr)
		{
			ColorSpace colorspace = graphicsDevice->GetSwapChainColorSpace(&swapChain);
			activePath->colorspace = colorspace;
			activePath->init(canvas);
			wi::profiler::gg_trace_mark("path-init");
			auto gg_r = wi::profiler::BeginRangeCPU("App-PreUpdate");
			activePath->PreUpdate();
			wi::profiler::EndRange(gg_r);
		}
		wi::profiler::gg_trace_mark("preupdate");

		// Fixed time update:
		auto range = wi::profiler::BeginRangeCPU("Fixed Update");
		{
			if (frameskip)
			{
				deltaTimeAccumulator += deltaTime;
				if (deltaTimeAccumulator > 10)
				{
					// application probably lost control, fixed update would take too long
					deltaTimeAccumulator = 0;
				}

				const float targetFrameRateInv = 1.0f / targetFrameRate;
				while (deltaTimeAccumulator >= targetFrameRateInv)
				{
					FixedUpdate();
					deltaTimeAccumulator -= targetFrameRateInv;
				}
			}
			else
			{
				FixedUpdate();
			}
		}
		wi::profiler::EndRange(range); // Fixed Update
		wi::profiler::gg_trace_mark("fixedupdate");

		// Variable-timed update:
		Update(deltaTime);
		wi::profiler::gg_trace_mark("update");

		Render();
		wi::profiler::gg_trace_mark("render");

		// Begin final compositing:
		// GGMAX diag: BeginCommandList can block on a fence/allocator when the GPU queue
		// is backed up — bracket it so a stall here is attributable.
		auto gg_r_bc = wi::profiler::BeginRangeCPU("App-BeginCmdCompose");
		CommandList cmd = graphicsDevice->BeginCommandList();
		wi::profiler::EndRange(gg_r_bc);
		wi::profiler::gg_trace_mark("begincmd-compose");

		// CrossFade texture save:
		if (fadeManager.crossFadeTextureSaveRequired)
		{
			Texture backbuffer = rendertargetPreHDR10.IsValid() ? rendertargetPreHDR10 : graphicsDevice->GetBackBuffer(&swapChain);
			if (
				fadeManager.crossFadeTexture.desc.width != backbuffer.desc.width ||
				fadeManager.crossFadeTexture.desc.height != backbuffer.desc.height ||
				fadeManager.crossFadeTexture.desc.format != backbuffer.desc.format
				)
			{
				TextureDesc desc = backbuffer.desc;
				desc.bind_flags = BindFlag::SHADER_RESOURCE;
				bool success = graphicsDevice->CreateTexture(&desc, nullptr, &fadeManager.crossFadeTexture);
				assert(success);
				graphicsDevice->SetName(&fadeManager.crossFadeTexture, "wiFadeManager::crossFadeTexture");
			}
			wi::renderer::PushBarrier(GPUBarrier::Image(&backbuffer, backbuffer.desc.layout, ResourceState::COPY_SRC));
			wi::renderer::PushBarrier(GPUBarrier::Image(&fadeManager.crossFadeTexture, fadeManager.crossFadeTexture.desc.layout, ResourceState::COPY_DST));
			wi::renderer::FlushBarriers(cmd);
			graphicsDevice->CopyResource(&fadeManager.crossFadeTexture, &backbuffer, cmd);
			wi::renderer::PushBarrier(GPUBarrier::Image(&fadeManager.crossFadeTexture, ResourceState::COPY_DST, fadeManager.crossFadeTexture.desc.layout));
			wi::renderer::PushBarrier(GPUBarrier::Image(&backbuffer, ResourceState::COPY_SRC, backbuffer.desc.layout));
			wi::renderer::FlushBarriers(cmd);
			fadeManager.crossFadeTextureSaveRequired = false;
		}

		wi::image::SetCanvas(canvas);
		wi::font::SetCanvas(canvas);
		Viewport viewport;
		viewport.width = (float)swapChain.desc.width;
		viewport.height = (float)swapChain.desc.height;
		graphicsDevice->BindViewports(1, &viewport, cmd);

		if (rendertargetPreHDR10.IsValid())
		{
			graphicsDevice->RenderPassBegin(&rendertargetPreHDR10, cmd, true);
		}
		else
		{
			graphicsDevice->RenderPassBegin(&swapChain, cmd);
		}
		Compose(cmd);
		graphicsDevice->RenderPassEnd(cmd);

		if (rendertargetPreHDR10.IsValid())
		{
			// In HDR10, we perform a final mapping from linear to HDR10, into the swapchain
			graphicsDevice->RenderPassBegin(&swapChain, cmd);
			wi::image::Params fx;
			fx.enableFullScreen();
			fx.enableHDR10OutputMapping();
			wi::image::Draw(&rendertargetPreHDR10, fx, cmd);
			graphicsDevice->RenderPassEnd(cmd);
		}

		// GGMAX 3.170: one-shot copy of THIS composed frame (the editor's level-load loading background,
		// GGLoadProgress.cpp). After the swapchain pass ended the back buffer is back in its SWAPCHAIN
		// (present) state - the same state the cross-fade copy above starts from. SDR only: under HDR10 the
		// loading frame falls back to a plain colour.
		if (ggCaptureComposedFrame)
		{
			ggCaptureComposedFrame = false;
			if (!rendertargetPreHDR10.IsValid())
			{
				Texture backbuffer = graphicsDevice->GetBackBuffer(&swapChain);
				if (
					!ggComposedFrame.IsValid() ||
					ggComposedFrame.desc.width != backbuffer.desc.width ||
					ggComposedFrame.desc.height != backbuffer.desc.height ||
					ggComposedFrame.desc.format != backbuffer.desc.format
					)
				{
					TextureDesc desc = backbuffer.desc;
					desc.bind_flags = BindFlag::SHADER_RESOURCE;
					desc.layout = ResourceState::SHADER_RESOURCE;
					if (!graphicsDevice->CreateTexture(&desc, nullptr, &ggComposedFrame))
						ggComposedFrame = {};
					else
						graphicsDevice->SetName(&ggComposedFrame, "GGMAX::ggComposedFrame");
				}
				if (ggComposedFrame.IsValid())
				{
					wi::renderer::PushBarrier(GPUBarrier::Image(&backbuffer, backbuffer.desc.layout, ResourceState::COPY_SRC));
					wi::renderer::PushBarrier(GPUBarrier::Image(&ggComposedFrame, ResourceState::SHADER_RESOURCE, ResourceState::COPY_DST));
					wi::renderer::FlushBarriers(cmd);
					graphicsDevice->CopyResource(&ggComposedFrame, &backbuffer, cmd);
					wi::renderer::PushBarrier(GPUBarrier::Image(&ggComposedFrame, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE));
					wi::renderer::PushBarrier(GPUBarrier::Image(&backbuffer, ResourceState::COPY_SRC, backbuffer.desc.layout));
					wi::renderer::FlushBarriers(cmd);
				}
			}
		}

		wi::input::ClearForNextFrame();
		wi::profiler::EndFrame(cmd);
		wi::profiler::gg_trace_mark("compose+endframe");
		{
			// GGMAX 1.32c: attribute the frame tail OUTSIDE the profiler's CPU-frame span.
			// SubmitCommandLists includes the queue submits + Present + swapchain pacing wait —
			// if this is large, the frame is present/swapchain-bound, not CPU/GPU-work-bound.
			// Plain timer into a global (profiler ranges reset across EndFrame/BeginFrame).
			wi::Timer gg_submit_timer;
			graphicsDevice->SubmitCommandLists();
			gg_app_submit_present_ms = (float)gg_submit_timer.elapsed_milliseconds();
		}
		wi::profiler::gg_trace_mark("submit-present");
		wi::renderer::UpdateGPUSuballocator();
		wi::profiler::gg_trace_mark("suballocator(run-end)");
	}

	void Application::Update(float dt)
	{
		auto range = wi::profiler::BeginRangeCPU("Update");

		infoDisplay.rect = {};

		wi::lua::SetDeltaTime(double(dt));
		wi::lua::Update();

		wi::backlog::Update(canvas, dt);

		wi::resourcemanager::UpdateStreamingResources(dt);

		if (activePath != nullptr)
		{
			activePath->Update(dt);
			activePath->PostUpdate();
		}

		wi::profiler::EndRange(range); // Update
	}

	void Application::FixedUpdate()
	{
		wi::lua::FixedUpdate();

		if (activePath != nullptr)
		{
			activePath->FixedUpdate();
		}
	}

	void Application::Render()
	{
		auto range = wi::profiler::BeginRangeCPU("Render");

		wi::lua::Render();

		if (activePath != nullptr)
		{
			activePath->PreRender();
			activePath->Render();
			activePath->PostRender();
		}

		wi::profiler::EndRange(range); // Render
	}

	void Application::Compose(CommandList cmd)
	{
		auto range = wi::profiler::BeginRangeCPU("Compose");
		ColorSpace colorspace = graphicsDevice->GetSwapChainColorSpace(&swapChain);

		if (activePath != nullptr)
		{
			activePath->Compose(cmd);
		}

		if (fadeManager.IsActive())
		{
			// display fade rect
			wi::image::Params fx;
			fx.enableFullScreen();
			fx.opacity = fadeManager.opacity;
			if (fadeManager.type == FadeManager::FadeType::FadeToColor)
			{
				fx.color = fadeManager.color;
				wi::image::Draw(nullptr, fx, cmd);
			}
			else if (fadeManager.type == FadeManager::FadeType::CrossFade)
			{
				wi::image::Draw(&fadeManager.crossFadeTexture, fx, cmd);
			}
		}
		else
		{
			fadeManager.crossFadeTexture = {};
		}

		// Draw the information display
		if (infoDisplay.active)
		{
			if (infoDisplay.rect.right > 0)
			{
				graphicsDevice->BindScissorRects(1, &infoDisplay.rect, cmd);
			}

			infodisplay_str.clear();
			if (infoDisplay.watermark)
			{
				infodisplay_str += "Wicked Engine ";
				infodisplay_str += wi::version::GetVersionString();
				infodisplay_str += " ";

#if defined(PLATFORM_WINDOWS_DESKTOP)
				infodisplay_str += "[Windows]";
#elif defined(PLATFORM_LINUX)
				infodisplay_str += "[Linux]";
#elif defined(PLATFORM_PS5)
				infodisplay_str += "[PS5]";
#elif defined(PLATFORM_XBOX)
				infodisplay_str += "[Xbox]";
#endif // PLATFORM

#if defined(_ARM)
				infodisplay_str += "[ARM]";
#elif defined(_WIN64)
				infodisplay_str += "[64-bit]";
#elif defined(_WIN32)
				infodisplay_str += "[32-bit]";
#endif // _ARM

				infodisplay_str += graphicsDevice->GetTag();

#ifdef _DEBUG
				infodisplay_str += "[DEBUG]";
#endif // _DEBUG
				if (graphicsDevice->IsDebugDevice())
				{
					infodisplay_str += "[debugdevice]";
				}
				infodisplay_str += "\n";
			}
			if (infoDisplay.device_name)
			{
				infodisplay_str += "Device: ";
				infodisplay_str += graphicsDevice->GetAdapterName();
				infodisplay_str += "\n";
			}
			if (infoDisplay.resolution)
			{
				infodisplay_str += "Resolution: ";
				infodisplay_str += std::to_string(canvas.GetPhysicalWidth());
				infodisplay_str += " x ";
				infodisplay_str += std::to_string(canvas.GetPhysicalHeight());
				infodisplay_str += " (";
				infodisplay_str += std::to_string(int(canvas.GetDPI()));
				infodisplay_str += " dpi)\n";
			}
			if (infoDisplay.logical_size)
			{
				infodisplay_str += "Logical Size: ";
				infodisplay_str += std::to_string(int(canvas.GetLogicalWidth()));
				infodisplay_str += " x ";
				infodisplay_str += std::to_string(int(canvas.GetLogicalHeight()));
				infodisplay_str += "\n";
			}
			if (infoDisplay.colorspace)
			{
				infodisplay_str += "Color Space: ";
				ColorSpace colorSpace = graphicsDevice->GetSwapChainColorSpace(&swapChain);
				switch (colorSpace)
				{
				default:
				case wi::graphics::ColorSpace::SRGB:
					infodisplay_str += "sRGB";
					break;
				case wi::graphics::ColorSpace::HDR10_ST2084:
					infodisplay_str += "ST.2084 (HDR10)";
					break;
				case wi::graphics::ColorSpace::HDR_LINEAR:
					infodisplay_str += "Linear (HDR)";
					break;
				}
				infodisplay_str += "\n";
			}
			if (infoDisplay.fpsinfo)
			{
				deltatimes[fps_avg_counter++ % arraysize(deltatimes)] = deltaTime;
				float displaydeltatime = deltaTime;
				if (fps_avg_counter > arraysize(deltatimes))
				{
					float avg_time = 0;
					for (int i = 0; i < arraysize(deltatimes); ++i)
					{
						avg_time += deltatimes[i];
					}
					displaydeltatime = avg_time / arraysize(deltatimes);
				}

				infodisplay_str += std::to_string(int(std::round(1.0f / displaydeltatime))) + " FPS\n";
			}
			if (infoDisplay.heap_allocation_counter)
			{
				infodisplay_str += "Heap allocations per frame: ";
#ifdef WICKED_ENGINE_HEAP_ALLOCATION_COUNTER
				infodisplay_str += std::to_string(number_of_heap_allocations.load());
				infodisplay_str += " (";
				infodisplay_str += std::to_string(size_of_heap_allocations.load());
				infodisplay_str += " bytes)\n";
				number_of_heap_allocations.store(0);
				size_of_heap_allocations.store(0);
#else
				infodisplay_str += "[disabled]\n";
#endif // WICKED_ENGINE_HEAP_ALLOCATION_COUNTER
			}
			if (infoDisplay.pipeline_count)
			{
				infodisplay_str += "Graphics pipelines active: ";
				infodisplay_str += std::to_string(graphicsDevice->GetActivePipelineCount());
				infodisplay_str += "\n";
			}

			if (infoDisplay.pipeline_creation)
			{
				int pipeline_creation = wi::renderer::IsPipelineCreationActive();
				if (pipeline_creation > 0)
				{
					infodisplay_str += "Pending pipeline creations by graphics driver: " + std::to_string(pipeline_creation) + ". Some rendering will be skipped.\n";
				}
			}

			wi::font::Params params = wi::font::Params(
				4 + canvas.PhysicalToLogical((uint32_t)infoDisplay.rect.left),
				4 + canvas.PhysicalToLogical((uint32_t)infoDisplay.rect.top),
				infoDisplay.size,
				wi::font::WIFALIGN_LEFT,
				wi::font::WIFALIGN_TOP,
				wi::Color::White(),
				wi::Color::Shadow()
			);
			params.shadow_softness = 0.4f;

			// Explanation: this compose pass is in LINEAR space if display output is linear or HDR10
			//	If HDR10, the HDR10 output mapping will be performed on whole image later when drawing to swapchain
			if (colorspace != ColorSpace::SRGB)
			{
				params.enableLinearOutputMapping(9);
			}

			params.cursor = wi::font::Draw(infodisplay_str, params, cmd);

			// VRAM:
			{
				GraphicsDevice::MemoryUsage vram = graphicsDevice->GetMemoryUsage();
				bool warn = false;
				if (vram.usage > vram.budget)
				{
					params.color = wi::Color::Error();
					warn = true;
				}
				else if (float(vram.usage) / float(vram.budget) > 0.9f)
				{
					params.color = wi::Color::Warning();
					warn = true;
				}
				if (infoDisplay.vram_usage || warn)
				{
					params.cursor = wi::font::Draw("VRAM usage: " + std::to_string(vram.usage / 1024 / 1024) + "MB / " + std::to_string(vram.budget / 1024 / 1024) + "MB\n", params, cmd);
					params.color = wi::Color::White();
				}
			}

			// Write warnings below:
			params.color = wi::Color::Warning();
#ifdef _DEBUG
			params.cursor = wi::font::Draw("Warning: This is a [DEBUG] build, performance will be slow!\n", params, cmd);
#endif
			if (graphicsDevice->IsDebugDevice())
			{
				params.cursor = wi::font::Draw("Warning: Graphics is in [debugdevice] mode, performance will be slow!\n", params, cmd);
			}

			// Write errors below:
			params.color = wi::Color::Error();
			if (wi::renderer::GetShaderMissingCount() > 0)
			{
				params.cursor = wi::font::Draw(std::to_string(wi::renderer::GetShaderMissingCount()) + " shaders missing! Check the backlog for more information!\n", params, cmd);
			}
			if (wi::renderer::GetShaderErrorCount() > 0)
			{
				params.cursor = wi::font::Draw(std::to_string(wi::renderer::GetShaderErrorCount()) + " shader compilation errors! Check the backlog for more information!\n", params, cmd);
			}
			if (wi::backlog::GetUnseenLogLevelMax() >= wi::backlog::LogLevel::Error)
			{
				params.cursor = wi::font::Draw("Errors found, check the backlog for more information!", params, cmd);
			}

			if (infoDisplay.colorgrading_helper)
			{
				wi::image::Draw(
					wi::texturehelper::getColorGradeDefault(),
					wi::image::Params(
						canvas.PhysicalToLogical((uint32_t)infoDisplay.rect.left),
						canvas.PhysicalToLogical((uint32_t)infoDisplay.rect.top),
						canvas.PhysicalToLogical(256),
						canvas.PhysicalToLogical(16)
					),
					cmd
				);
			}

			if (infoDisplay.rect.right > 0)
			{
				Rect rect;
				rect.right = canvas.width;
				rect.bottom = canvas.height;
				graphicsDevice->BindScissorRects(1, &rect, cmd);
			}
		}

		wi::profiler::DrawData(canvas, 4, 10, cmd, colorspace);

		wi::backlog::Draw(canvas, cmd, colorspace);

		wi::profiler::EndRange(range); // Compose
	}

	void Application::Exit()
	{
		wi::platform::Exit();
	}

	void Application::SetWindow(wi::platform::window_type window)
	{
		// ★★★ GGMAX 3.26 - RE-ENTRANCY GUARD.
		//
		// This function has no in-frame state of any kind (`initialized` is a one-shot lazy-init
		// latch, not a guard). Entered mid-frame it mutates five things the recorded command list
		// depends on: the window, the global device pointer, the canvas, the swapchain (whose desc
		// is overwritten and whose backbuffers and RTV descriptors are FREED before any HRESULT is
		// examined) and rendertargetPreHDR10, which the interrupted frame has already opened a
		// render pass on and drawn from.
		//
		// ⚠ This matters well beyond the modal-dialog crash that exposed it. GameGuru runs NESTED
		// MESSAGE PUMPS during ordinary level loading - EmptyMessages() dispatches everything but
		// WM_QUIT from 100+ call sites, and StartForceRender() pumps and then re-enters a whole
		// frame via master.RunCustom(). A WM_SIZE through either of those runs this teardown under
		// recorded work with no error box involved at all.
		//
		// Deferring rather than dropping: a resize that arrives at a bad moment is still a resize
		// the user asked for, so Run() replays it once the frame is finished.
		static bool gg_inSetWindow = false;
		if (gg_inSetWindow || gg_in_frame)
		{
			gg_resize_pending = true;
			wilog_warning("SetWindow deferred: called %s. The resize will be applied at the top of "
				"the next frame.", gg_inSetWindow ? "re-entrantly" : "while a frame was recording");
			return;
		}
		struct GGSetWindowScope
		{
			bool& f;
			const bool prev;
			GGSetWindowScope(bool& b) : f(b), prev(b) { f = true; }
			~GGSetWindowScope() { f = prev; }   // save/restore, same reason as GGFrameScope
		} gg_scope(gg_inSetWindow);

		// A6: remember which thread the message loop lives on, so wi::platform::Exit() called from a
		// threadpool thread can reach it. SetWindow always runs on the main thread (InitInstance and
		// WndProc both do).
		wi::platform::SetMainThread();

		this->window = window;

		// User can also create a graphics device if custom logic is desired, but they must do before this function!
		if (graphicsDevice == nullptr)
		{
			ValidationMode validationMode = ValidationMode::Disabled;
			if (wi::arguments::HasArgument("debugdevice"))
			{
				validationMode = ValidationMode::Enabled;
			}
			if (wi::arguments::HasArgument("gpuvalidation"))
			{
				validationMode = ValidationMode::GPU;
			}
			if (wi::arguments::HasArgument("gpu_verbose"))
			{
				validationMode = ValidationMode::Verbose;
			}

			GPUPreference preference = GPUPreference::Discrete;
			if (wi::arguments::HasArgument("igpu"))
			{
				preference = GPUPreference::Integrated;
			}
			else if (wi::arguments::HasArgument("nvidiagpu"))
			{
				preference = GPUPreference::Nvidia;
			}
			else if (wi::arguments::HasArgument("amdgpu"))
			{
				preference = GPUPreference::AMD;
			}
			else if (wi::arguments::HasArgument("intelgpu"))
			{
				preference = GPUPreference::Intel;
			}

#ifdef PLATFORM_PS5
			wi::renderer::SetShaderPath(wi::renderer::GetShaderPath() + "ps5/");
			graphicsDevice = std::make_unique<GraphicsDevice_PS5>(validationMode);

#else
			bool use_dx12 = wi::arguments::HasArgument("dx12");
			bool use_vulkan = wi::arguments::HasArgument("vulkan");

#ifndef WICKEDENGINE_BUILD_DX12
			if (use_dx12) {
				wi::helper::messageBox("The engine was built without DX12 support!", "Error");
				use_dx12 = false;
			}
#endif // WICKEDENGINE_BUILD_DX12
#ifndef WICKEDENGINE_BUILD_VULKAN
			if (use_vulkan) {
				wi::helper::messageBox("The engine was built without Vulkan support!", "Error");
				use_vulkan = false;
			}
#endif // WICKEDENGINE_BUILD_VULKAN

			if (!use_dx12 && !use_vulkan)
			{
#if defined(WICKEDENGINE_BUILD_DX12)
				use_dx12 = true;
#elif defined(WICKEDENGINE_BUILD_VULKAN)
				use_vulkan = true;
#else
				wi::backlog::post("No rendering backend is enabled! Please enable at least one so we can use it as default", wi::backlog::LogLevel::Error);
				assert(false);
#endif
			}
			assert(use_dx12 || use_vulkan);

			if (use_vulkan)
			{
#ifdef WICKEDENGINE_BUILD_VULKAN
				wi::renderer::SetShaderPath(wi::renderer::GetShaderPath() + "spirv/");
				graphicsDevice = std::make_unique<GraphicsDevice_Vulkan>(window, validationMode, preference);
#endif
			}
			else if (use_dx12)
			{
#ifdef WICKEDENGINE_BUILD_DX12
#ifdef PLATFORM_XBOX
				wi::renderer::SetShaderPath(wi::renderer::GetShaderPath() + "hlsl6_xs/");
#else
				wi::renderer::SetShaderPath(wi::renderer::GetShaderPath() + "hlsl6/");
#endif // PLATFORM_XBOX
				graphicsDevice = std::make_unique<GraphicsDevice_DX12>(validationMode, preference);
#endif
			}
#endif // PLATFORM_PS5
		}
		wi::graphics::GetDevice() = graphicsDevice.get();

		canvas.init(window);

		SwapChainDesc desc = swapChain.desc;
		if (!swapChain.IsValid())
		{
			// initialize for the first time
			desc.buffer_count = 3;
			if (graphicsDevice->CheckCapability(GraphicsDeviceCapability::R9G9B9E5_SHAREDEXP_RENDERABLE))
			{
				desc.format = Format::R9G9B9E5_SHAREDEXP;
			}
			else
			{
				desc.format = Format::R10G10B10A2_UNORM;
			}
		}
		desc.width = canvas.GetPhysicalWidth();
		desc.height = canvas.GetPhysicalHeight();
		desc.allow_hdr = allow_hdr;
		// ⚠ GGMAX 3.26: this bool used to be consumed only by an assert, which compiles out under
		// NDEBUG - so a refused or failed swapchain creation carried straight on into the HDR10
		// rendertarget reset and then into a frame with no backbuffers.
		const bool gg_swapchain_ok = graphicsDevice->CreateSwapChain(&desc, window, &swapChain);
		assert(gg_swapchain_ok);
		if (!gg_swapchain_ok)
		{
			wilog_error("SetWindow: CreateSwapChain failed or was refused; leaving the previous "
				"swapchain state alone rather than continuing with an invalid one.");
			return;
		}

		rendertargetPreHDR10 = {};

#ifdef PLATFORM_PS5
		// PS5 swapchain resolution was decided in CreateSwapchain(), so reinit canvas:
		canvas.init(swapChain.desc.width, swapChain.desc.height);
#endif // PLATFORM_PS5

		swapChainVsyncChangeEvent = wi::eventhandler::Subscribe(wi::eventhandler::EVENT_SET_VSYNC, [this](uint64_t userdata) {
			// GGMAX BR-0037: GameGuru re-applies VSync with every settings change (each tick of any Tab-Tab
			// slider), and this rebuilt the swapchain every time: a GPU drain + ResizeBuffers + SetColorSpace1
			// for a value that had not changed. On a full-screen window that can take the display out of and back
			// into direct flip on each tick (a tester's NVIDIA screen went black until he left the game, while
			// recordings stayed clean). Rebuild only when the value really changes.
			if (swapChain.IsValid() && swapChain.desc.vsync == (userdata != 0) && !gg_vsync_always_rebuild)
				return;
			SwapChainDesc desc = swapChain.desc;
			desc.vsync = userdata != 0;
			bool success = graphicsDevice->CreateSwapChain(&desc, nullptr, &swapChain);
			assert(success);
			});

	}

	void Application::SetFullScreen(bool fullscreen)
	{
#if defined(PLATFORM_WINDOWS_DESKTOP)

		// Based on: https://devblogs.microsoft.com/oldnewthing/20100412-00/?p=14353
		static WINDOWPLACEMENT wp = {};
		DWORD dwStyle = GetWindowLong(window, GWL_STYLE);
		bool currently_windowed = dwStyle & WS_OVERLAPPEDWINDOW;
		if (currently_windowed && fullscreen) {
			MONITORINFO mi = { sizeof(mi) };
			if (GetWindowPlacement(window, &wp) &&
				GetMonitorInfo(MonitorFromWindow(window,
					MONITOR_DEFAULTTOPRIMARY), &mi)) {
				SetWindowLong(window, GWL_STYLE,
					dwStyle & ~WS_OVERLAPPEDWINDOW);
				SetWindowPos(window, HWND_TOP,
					mi.rcMonitor.left, mi.rcMonitor.top,
					mi.rcMonitor.right - mi.rcMonitor.left,
					mi.rcMonitor.bottom - mi.rcMonitor.top,
					SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
			}
		}
		else if (!currently_windowed && !fullscreen) {
			SetWindowLong(window, GWL_STYLE,
				dwStyle | WS_OVERLAPPEDWINDOW);
			SetWindowPlacement(window, &wp);
			SetWindowPos(window, NULL, 0, 0, 0, 0,
				SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER |
				SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
		}

#elif defined(PLATFORM_LINUX)
		SDL_SetWindowFullscreen(window, fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
#endif // PLATFORM_WINDOWS_DESKTOP
	}

	bool Application::IsScriptReplacement() const
	{
		return wi::helper::FileExists(rewriteable_startup_script_text);
	}
}


#ifdef WICKED_ENGINE_HEAP_ALLOCATION_COUNTER
// Heap alloc replacements are used to count heap allocations:
//	It is good practice to reduce the amount of heap allocations that happen during the frame,
//	so keep an eye on the info display of the engine while Application::InfoDisplayer::heap_allocation_counter is enabled

void* operator new(std::size_t size) {
	number_of_heap_allocations.fetch_add(1);
	size_of_heap_allocations.fetch_add(size);
	void* p = malloc(size);
	if (!p) throw std::bad_alloc();
	return p;
}
void* operator new[](std::size_t size) {
	number_of_heap_allocations.fetch_add(1);
	size_of_heap_allocations.fetch_add(size);
	void* p = malloc(size);
	if (!p) throw std::bad_alloc();
	return p;
}
void* operator new[](std::size_t size, const std::nothrow_t&) throw() {
	number_of_heap_allocations.fetch_add(1);
	size_of_heap_allocations.fetch_add(size);
	return malloc(size);
}
void* operator new(std::size_t size, const std::nothrow_t&) throw() {
	number_of_heap_allocations.fetch_add(1);
	size_of_heap_allocations.fetch_add(size);
	return malloc(size);
}
void operator delete(void* ptr) throw() { free(ptr); }
void operator delete (void* ptr, const std::nothrow_t&) throw() { free(ptr); }
void operator delete[](void* ptr) throw() { free(ptr); }
void operator delete[](void* ptr, const std::nothrow_t&) throw() { free(ptr); }
#endif // WICKED_ENGINE_HEAP_ALLOCATION_COUNTER
