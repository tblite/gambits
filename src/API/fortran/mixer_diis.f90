module gambits_api_diis
   use iso_c_binding
   implicit none
   public

   interface
      type(c_ptr) function c_new_diis(ctx, ndim, memory, alpha, overlap, nao, runmode, io_prec, prec) bind(C,name="SetupDIIS")
         use iso_c_binding
         type(c_ptr), value :: ctx
         integer(c_int), value :: ndim
         integer(c_int), value :: memory
         real(c_double), value :: alpha
         real(c_double), intent(in) :: overlap(*)
         integer(c_int), value :: nao
         integer(c_int), value :: runmode
         integer(c_int), value :: io_prec
         integer(c_int), value :: prec
      end function c_new_diis

      subroutine set_mixer_data_dp(ctx, mixer, target, size) bind(C,name="SetDataDP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         real(c_double), intent(in) :: target(*)
         integer(c_int), value, intent(in) :: size
      end subroutine set_mixer_data_dp

      subroutine set_mixer_data_sp(ctx, mixer, target, size) bind(C,name="SetDataSP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         real(c_float), intent(in) :: target(*)
         integer(c_int), value, intent(in) :: size
      end subroutine set_mixer_data_sp

      subroutine get_mixer_data_dp(ctx, mixer, target, size) bind(C,name="GetDataDP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         real(c_double), intent(inout) :: target(*)
         integer(c_int), value, intent(in) :: size
      end subroutine get_mixer_data_dp

      subroutine get_mixer_data_sp(ctx, mixer, target, size) bind(C,name="GetDataSP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         real(c_float), intent(inout) :: target(*)
         integer(c_int), value, intent(in) :: size
      end subroutine get_mixer_data_sp

      subroutine diff_mixer_data_dp(ctx, mixer, target, size) bind(C,name="DiffDataDP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         real(c_double), intent(in) :: target(*)
         integer(c_int), value, intent(in) :: size
      end subroutine diff_mixer_data_dp

      subroutine diff_mixer_data_sp(ctx, mixer, target, size) bind(C,name="DiffDataSP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         real(c_float), intent(in) :: target(*)
         integer(c_int), value, intent(in) :: size
      end subroutine diff_mixer_data_sp

      subroutine next_diis_data_dp(ctx, mixer, iter, density) bind(C,name="NextDP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         integer(c_int), value, intent(in) :: iter
         real(c_double), intent(in) :: density(*)
      end subroutine next_diis_data_dp

      subroutine next_diis_data_sp(ctx, mixer, iter, density) bind(C,name="NextSP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         integer(c_int), value, intent(in) :: iter
         real(c_float), intent(in) :: density(*)
      end subroutine next_diis_data_sp

      pure double precision function get_diis_error_dp(ctx, mixer, iter, dummy) &
      & bind(C,name="GetErrorDP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         integer(c_int), value, intent(in) :: iter
         real(c_double), value, intent(in) :: dummy
      end function get_diis_error_dp

      pure real function get_diis_error_sp(ctx, mixer, iter, dummy) &
      & bind(C,name="GetErrorSP")
         use iso_c_binding
         type(c_ptr), value, intent(in) :: ctx
         type(c_ptr), value, intent(in) :: mixer
         integer(c_int), value, intent(in) :: iter
         real(c_float), value, intent(in) :: dummy
      end function get_diis_error_sp

      subroutine destroy_mixer(ctx, mixer) bind(C,name="Destroy")
         use iso_c_binding
         type(c_ptr), value :: ctx
         type(c_ptr), value :: mixer
      end subroutine destroy_mixer

      subroutine get_timing(ctx, mixer) bind(C,name="GetTiming")
         use iso_c_binding
         type(c_ptr), value :: ctx
         type(c_ptr), value :: mixer
      end subroutine get_timing

   end interface

end module gambits_api_diis
